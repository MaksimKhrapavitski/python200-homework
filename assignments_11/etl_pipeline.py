# Video demonstration:
# https://youtu.be/e_j2XpLyEz0


import os
import requests

from dotenv import load_dotenv
from supabase import create_client
from openai import OpenAI
from prefect import task, flow

from weather_model import WeatherClassifier

LATITUDE = 35.23
LONGITUDE = -80.84

OPEN_METEO_URL = "https://archive-api.open-meteo.com/v1/archive"


# Load environment variables
load_dotenv()

# Connect to Supabase
supabase = create_client(
    os.environ["SUPABASE_URL"],
    os.environ["SUPABASE_KEY"],
)

# Connect to OpenAI
openai_client = OpenAI(
    api_key=os.environ["OPENAI_API_KEY"]
)

# Load the trained ML model
classifier = WeatherClassifier(
    "models/weather_classifier.pkl"
)

@task(retries=2, retry_delay_seconds=10)
def extract() -> list[dict]:
    """Fetch daily weather data for Charlotte in 2023."""

    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "start_date": "2023-01-01",
        "end_date": "2023-12-31",
        "daily": [
            "temperature_2m_max",
            "temperature_2m_min",
            "precipitation_sum",
            "wind_speed_10m_max",
        ],
        "timezone": "America/New_York",
    }

    response = requests.get(OPEN_METEO_URL, params=params, timeout=30)
    response.raise_for_status()

    daily = response.json()["daily"]

    records = [
        {
            "date": daily["time"][i],
            "temperature_2m_max": daily["temperature_2m_max"][i],
            "temperature_2m_min": daily["temperature_2m_min"][i],
            "precipitation_sum": daily["precipitation_sum"][i],
            "wind_speed_10m_max": daily["wind_speed_10m_max"][i],
        }
        for i in range(len(daily["time"]))
    ]

    print(f"Fetched {len(records)} daily weather records.")

    return records


@task(retries=2, retry_delay_seconds=5)
def load_raw(records: list[dict]) -> int:
    """Upsert raw weather records into Supabase."""

    if not records:
        print("No raw records to load.")
        return 0

    response = (
        supabase
        .table("weather_raw")
        .upsert(
            records,
            on_conflict="date"
        )
        .execute()
    )

    rows_upserted = len(response.data or [])

    print(f"Raw weather records upserted: {rows_upserted}")

    return rows_upserted


SYSTEM_PROMPT = (
    "You are writing a one-sentence running recommendation "
    "for a daily weather summary app. "
    "You will receive weather conditions for a single day "
    "and a machine learning prediction about whether the "
    "day is good for running. "
    "Write exactly one sentence — direct, practical, "
    "and specific to the conditions. "
    "Do not use bullet points, headers, or phrases like "
    "'Based on the data'."
)


@task
def transform() -> list[dict]:
    """Classify unprocessed weather records and add LLM recommendations."""

    # Step 1: Fetch raw weather records
    raw_response = (
        supabase
        .table("weather_raw")
        .select("*")
        .execute()
    )

    raw_records = raw_response.data or []

    # Step 2: Fetch dates already enriched
    enriched_response = (
        supabase
        .table("weather_enriched")
        .select("date")
        .execute()
    )

    enriched_records = enriched_response.data or []

    already_enriched = {
        record["date"] for record in enriched_records
    }

    # Step 3: Keep only unprocessed records
    unprocessed_records = [
        record
        for record in raw_records
        if record["date"] not in already_enriched
    ]

    print(f"Total raw records: {len(raw_records)}")
    print(f"Already enriched: {len(already_enriched)}")
    print(f"Records to process: {len(unprocessed_records)}")

    if not unprocessed_records:
        print("No new records to transform.")
        return []

    # Step 4: Run the ML classifier
    predictions = classifier.predict(unprocessed_records)

    enrichment_records = []

    # Step 5: Generate an LLM recommendation for each record
    for index, (raw, prediction) in enumerate(
        zip(unprocessed_records, predictions),
        start=1,
    ):
        good_for_running = prediction.label == "good"

        user_message = (
            f"Date: {raw['date']}\n"
            f"High: {raw['temperature_2m_max']}°C, "
            f"Low: {raw['temperature_2m_min']}°C\n"
            f"Precipitation: {raw['precipitation_sum']} mm\n"
            f"Max wind speed: {raw['wind_speed_10m_max']} km/h\n"
            f"Model prediction: "
            f"{'good for running' if good_for_running else 'not ideal for running'} "
            f"(confidence: {prediction.probability:.0%})"
        )

        try:
            response = openai_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_message},
                ],
                max_tokens=100,
            )

            content = response.choices[0].message.content

            llm_summary = (
                content.strip()
                if content and content.strip()
                else "Recommendation unavailable."
            )

        except Exception as error:
            print(f"OpenAI error for {raw['date']}: {error}")
            llm_summary = "Recommendation unavailable."

        enrichment_records.append({
            "date": raw["date"],
            "good_for_running": good_for_running,
            "confidence": prediction.probability,
            "llm_summary": llm_summary,
        })

        if index % 50 == 0 or index == len(unprocessed_records):
            print(
                f"Processed {index}/{len(unprocessed_records)} records."
            )

    return enrichment_records


@task(retries=2, retry_delay_seconds=5)
def load_enriched(enrichment_records: list[dict]) -> int:
    """Upsert enriched weather records into Supabase."""

    if not enrichment_records:
        print("No enrichment records to load.")
        return 0

    response = (
        supabase
        .table("weather_enriched")
        .upsert(
            enrichment_records,
            on_conflict="date"
        )
        .execute()
    )

    rows_upserted = len(response.data or [])

    print(f"Enriched records upserted: {rows_upserted}")

    return rows_upserted


@flow(log_prints=True)
def weather_etl_flow():
    """Run the complete weather ETL pipeline."""

    print("Starting weather ETL pipeline...")

    # Step 1: Extract weather data
    raw_records = extract()

    # Step 2: Load raw records into Supabase
    load_raw(raw_records)

    # Step 3: Classify and enrich unprocessed records
    enrichment_records = transform()

    # Step 4: Load enriched records into Supabase
    load_enriched(enrichment_records)

    print("Weather ETL pipeline completed successfully.")


if __name__ == "__main__":
    weather_etl_flow()