
# Video demonstration: https://youtu.be/nSGLjNdPjoQ

import os

from dotenv import load_dotenv
from supabase import create_client
from openai import OpenAI
from prefect import task, flow

from weather_model import WeatherClassifier


# Load environment variables from .env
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

# Step 1: Incremental Read

@task
def read_unprocessed_records():
    """
    Fetch raw weather records and identify dates
    that have not been enriched yet.
    """

    # Fetch all records from weather_raw
    raw_response = (
        supabase
        .table("weather_raw")
        .select("*")
        .execute()
    )

    raw_records = raw_response.data or []

    # Fetch dates already present in weather_enriched
    enriched_response = (
        supabase
        .table("weather_enriched")
        .select("date")
        .execute()
    )

    enriched_records = enriched_response.data or []

    # Create a set of dates that have already been processed
    already_enriched = {
        record["date"] for record in enriched_records
    }

    # Keep only records whose dates are not in weather_enriched
    unprocessed_records = [
        record
        for record in raw_records
        if record["date"] not in already_enriched
    ]

    # Print a summary
    print(f"Total raw records: {len(raw_records)}")
    print(f"Already enriched: {len(enriched_records)}")
    print(f"Records to process: {len(unprocessed_records)}")

    return raw_records, unprocessed_records

# Step 2: ML Transform

@task
def classify_records(unprocessed_records):
    """
    Run the ML classifier on unprocessed weather records.
    """

    # Run predictions for all unprocessed records
    predictions = classifier.predict(unprocessed_records)

    # Build enrichment records
    enrichment_records = []

    for record, prediction in zip(unprocessed_records, predictions):
        enrichment_records.append({
            "date": record["date"],
            "good_for_running": prediction.label == "good",
            "confidence": prediction.probability,
        })

    # Count days classified as good
    good_days = sum(
        record["good_for_running"]
        for record in enrichment_records
    )

    # Calculate confidence range
    if enrichment_records:
        confidence_values = [
            record["confidence"]
            for record in enrichment_records
        ]

        min_confidence = min(confidence_values)
        max_confidence = max(confidence_values)

        print(f"Days classified as good: {good_days}")
        print(
            f"Confidence range: "
            f"{min_confidence:.4f} - {max_confidence:.4f}"
        )
    else:
        print("No new records to classify.")

    return enrichment_records

# Step 3: LLM Transform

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

def make_user_message(raw, prediction):
    """
    Build a user message containing weather features
    and the ML prediction for one day.
    """

    prediction_text = (
        "good for running"
        if prediction["good_for_running"]
        else "not ideal for running"
    )

    user_message = (
        f"Date: {raw['date']}\n"
        f"High: {raw['temperature_2m_max']}°C, "
        f"Low: {raw['temperature_2m_min']}°C\n"
        f"Precipitation: {raw['precipitation_sum']} mm\n"
        f"Max wind speed: {raw['wind_speed_10m_max']} km/h\n"
        f"Model prediction: {prediction_text} "
        f"(confidence: {prediction['confidence']:.0%})"
    )

    return user_message

@task
def enrich_records(enrichment_records, raw_records):
    """
    Add an LLM-generated recommendation to each enrichment record.
    """

    # Create a lookup dictionary using the date
    raw_by_date = {
        record["date"]: record
        for record in raw_records
    }

    total = len(enrichment_records)

    for index, enrichment in enumerate(enrichment_records, start=1):
        raw = raw_by_date[enrichment["date"]]

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": make_user_message(raw, enrichment),
            },
        ]

        try:
            response = openai_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=messages,
                max_tokens=100,
            )

            content = response.choices[0].message.content

            enrichment["llm_summary"] = (
                content.strip()
                if content and content.strip()
                else "Recommendation unavailable."
            )

        except Exception as e:
            print(f"API error on {enrichment['date']}: {e}")
            enrichment["llm_summary"] = "Recommendation unavailable."

        # Print progress every 50 records
        if index % 50 == 0 or index == total:
            print(f"LLM enriched {index}/{total} records")

    return enrichment_records

# Step 4: Load

@task
def load_records(enrichment_records):
    """
    Save enriched weather records to Supabase.
    """

    if not enrichment_records:
        print("No records to load.")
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

    print(f"Rows upserted: {rows_upserted}")

    return rows_upserted

# Step 5: Verify Results

def verify_results():
    """
    Verify the enriched records stored in Supabase.
    """

    response = (
        supabase
        .table("weather_enriched")
        .select("*")
        .execute()
    )

    records = response.data or []

    print(f"\nTotal enriched records: {len(records)}")

    print("\nFive sample records:")

    for record in records[:5]:
        print(f"\nDate: {record['date']}")
        print(f"Good for running: {record['good_for_running']}")
        print(f"Confidence: {record['confidence']}")
        print(f"LLM summary: {record['llm_summary']}")

    good_days = sum(
        1 for record in records
        if record["good_for_running"]
    )

    print(f"\nTotal good days: {good_days}")

    
# Step 7: Prefect Flow

@flow(log_prints=True)
def double_transform_flow():
    """
    Run the complete weather enrichment pipeline.
    """

    # Step 1: Read unprocessed records
    raw_records, unprocessed_records = read_unprocessed_records()

    if not unprocessed_records:
        print("No new records to process.")
        verify_results()
        return

    # Step 2: ML classification
    enrichment_records = classify_records(unprocessed_records)

    # Step 3: LLM enrichment
    enrichment_records = enrich_records(
        enrichment_records,
        raw_records
    )

    # Step 4: Load records into Supabase
    load_records(enrichment_records)

    # Step 5: Verify results
    verify_results()



# Step 8: Reflection
#
# 1. If the ML classifier was trained using weather data
# from a different city than Charlotte, NC, its predictions
# might not be completely accurate. Different cities can have
# different climates and weather patterns. For example,
# temperatures and precipitation that are normal in one city
# might be unusual in another. This difference in data
# distribution could reduce the model's accuracy.
#
# 2. The LLM does not override the ML classifier in this
# pipeline. It receives the weather features and the model's
# prediction and generates a natural-language recommendation.
# The LLM is purely additive because it creates an explanation
# without changing the original good_for_running value.
# This separation keeps the classification consistent while
# making the results easier for users to understand.
#
# 3. With 50,000 records, my main concerns would be API cost
# and processing time. Sending an individual LLM request for
# every record would be expensive and could take a long time.
# I would address this by processing only new records,
# using batching or controlled concurrency where supported,
# monitoring API rate limits, and caching existing results.
# I would also consider whether every record really needs
# an LLM-generated recommendation.

if __name__ == "__main__":
    double_transform_flow()