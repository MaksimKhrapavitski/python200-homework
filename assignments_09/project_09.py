# Week 9 Assignment Video:
https://youtu.be/BD3GEbwltFA

import requests

from warmup_09 import get_client


# ==========================================
# Step 1: Extract
# ==========================================

def extract_weather_data():
    """Fetch daily weather data for Charlotte for 2023."""

    url = "https://archive-api.open-meteo.com/v1/archive"

    params = {
        "latitude": 35.23,
        "longitude": -80.84,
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

    response = requests.get(url, params=params, timeout=30)

    # Raise an error if the API request was unsuccessful.
    response.raise_for_status()

    data = response.json()

    print("API response received successfully!")
    print("Location:", data["latitude"], data["longitude"])
    print("Timezone:", data["timezone"])
    print("Daily variables:", data["daily_units"])

    return data


# ==========================================
# Step 2: Transform
# ==========================================

def transform_weather_data(data):
    """Convert columnar API data into a list of row dictionaries."""

    daily = data["daily"]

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

    print("First record:", records[0])
    print("Last record:", records[-1])
    print("Total records:", len(records))

    # A full year in 2023 should contain 365 daily records.
    # If fewer records are returned, some dates may be missing
    # from the API response or unavailable in the source data.
    # We received the number printed above.

    return records


# ==========================================
# Step 3: Load
# ==========================================

def load_weather_data(supabase, records):
    """Upsert weather records into the weather_raw table."""

    response = (
        supabase.table("weather_raw")
        .upsert(records, on_conflict="date")
        .execute()
    )

    print("Rows upserted:", len(response.data))

    return response.data

# Step 3 — Load
# Running the pipeline twice upserted the same 365 records.
# This demonstrates idempotency: rerunning the pipeline
# does not create duplicate records because date is the
# conflict key.

# ==========================================
# Step 4: Verify
# ==========================================

def verify_weather_data(supabase):
    """Verify the records stored in weather_raw."""

    # Get all dates to calculate the total row count
    response = (
        supabase.table("weather_raw")
        .select("date")
        .order("date")
        .execute()
    )

    dates = response.data

    print("\n--- Verification ---")
    print("Total rows:", len(dates))

    if dates:
        print("Earliest date:", dates[0]["date"])
        print("Latest date:", dates[-1]["date"])

    # Look for July 4, 2023
    july_fourth = (
        supabase.table("weather_raw")
        .select("*")
        .eq("date", "2023-07-04")
        .execute()
    )

    if july_fourth.data:
        print("July 4, 2023 record:", july_fourth.data[0])
    else:
        # If the exact date is missing, find the nearest available date
        nearest = (
            supabase.table("weather_raw")
            .select("*")
            .gte("date", "2023-07-01")
            .lte("date", "2023-07-07")
            .order("date")
            .limit(1)
            .execute()
        )

        print("July 4 is missing. Nearest available record:", nearest.data)


# ==========================================
# Main
# ==========================================

if __name__ == "__main__":
    supabase = get_client()

    weather_data = extract_weather_data()

    records = transform_weather_data(weather_data)

    load_weather_data(supabase, records)
    verify_weather_data(supabase)

