# ==========================================
# Part 1: Warmup
# ==========================================

# Q1: What two pieces of information does supabase-py need?
#
# 1. Project URL — the unique URL of our Supabase project.
# 2. API Key (anon key) — used to authenticate our application.
#
# Both values can be found in:
# Supabase Dashboard -> Project Settings -> API.
#
# We should never hardcode these credentials in our Python code.
# Instead, we store them in environment variables in a .env file.
# This helps protect sensitive information from being exposed
# in source code or uploaded to GitHub.


from datetime import date
import os
from dotenv import load_dotenv
from supabase import create_client


def get_client():
    """Create and return a Supabase client using environment variables."""
    load_dotenv()

    supabase_url = os.getenv("SUPABASE_URL")
    supabase_key = os.getenv("SUPABASE_KEY")

    if not supabase_url or not supabase_key:
        raise ValueError(
            "Missing SUPABASE_URL or SUPABASE_KEY in environment variables."
        )

    return create_client(supabase_url, supabase_key)

# Q3
# Row Level Security (RLS) is a PostgreSQL security feature
# that controls which rows users can access in a database table.
#
# We disabled RLS for this course to make it easier for our
# Python scripts to read and write data without configuring
# additional security policies.
#
# In a real-world application, RLS should often remain enabled.
# For example, in a banking or healthcare application, it can
# ensure that users can only access their own records.

# supabase-py CRUD
# CRUD Question 1

def insert_test_record(supabase):
    """Insert one test weather record into weather_raw."""
    record = {
        "date": date.today().isoformat(),
        "temperature_2m_max": 25.5,
        "temperature_2m_min": 16.2,
        "precipitation_sum": 0.0,
        "wind_speed_10m_max": 12.5,
    }

    response = supabase.table("weather_raw").insert(record).execute()

    print("Inserted record:", response.data)
    return response.data

# If we run this function twice on the same day,
# the second insert will fail because date is the primary key.
#
# To make the operation safe to run multiple times,
# we can use upsert() with date as the conflict key.


#2. CRUD Question 2 — Select by date range

def get_records_by_date_range(supabase, start, end):
    """Return weather records within an inclusive date range."""
    response = (
        supabase.table("weather_raw")
        .select("*")
        .gte("date", start)
        .lte("date", end)
        .execute()
    )

    return response.data


    # CRUD Question 3 — Insert vs Upsert

# INSERT creates a new row in the database.
# If a row with the same primary key already exists,
# INSERT will fail with a duplicate key error.
#
# UPSERT inserts a new row or updates an existing row
# when a conflict occurs on the specified key.
#
# Example:
# Use INSERT when adding a new user account that
# must not already exist.
#
# Use UPSERT when loading daily weather data.
# If the weather record for a date already exists,
# UPSERT updates it instead of creating a duplicate.

def safe_upsert(supabase, records):
    """Insert or update weather records using date as the conflict key."""
    response = (
        supabase.table("weather_raw")
        .upsert(records, on_conflict="date")
        .execute()
    )

    print("Rows affected:", len(response.data))
    return response.data

# Idempotency
#
# Idempotency means that running the same operation
# multiple times produces the same final result as
# running it once.
#
# It is important in a data pipeline because scripts
# can fail, stop unexpectedly, or need to be restarted.
#
# Example:
# A pipeline loads 365 daily weather records.
# If the script crashes after loading 200 records
# and is restarted, a non-idempotent INSERT operation
# may fail when it tries to insert those same 200 records again.
#
# Using UPSERT with date as the conflict key allows the pipeline
# to safely process the records again without creating duplicates.

if __name__ == "__main__":
    supabase = get_client()

    today = date.today().isoformat()

    records = get_records_by_date_range(
        supabase,
        today,
        today,
    )

    print("Records found:", records)

    safe_upsert(supabase, records)