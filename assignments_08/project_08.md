# Week 8 Project — Cloud Setup and Cost Analysis

## Part A: Supabase Setup

### Project Information

- Project name: `python200`
- Cloud provider: Supabase
- Database: PostgreSQL
- Region: East US (Ohio)

### Database Configuration

Successfully created the following tables:

**1. weather_raw**

Stores raw weather data:
- `date` — date (Primary Key)
- `temperature_2m_max` — numeric
- `temperature_2m_min` — numeric
- `precipitation_sum` — numeric
- `wind_speed_10m_max` — numeric
- `loaded_at` — timestamptz

**2. weather_enriched**

Stores enriched weather data:
- `date` — date (Primary Key, Foreign Key referencing `weather_raw.date`)
- `good_for_running` — boolean
- `confidence` — numeric
- `llm_summary` — text
- `enriched_at` — timestamptz

Row Level Security (RLS) was disabled on both tables as required by the assignment.

### Environment Variables

The local `.env` file contains the following configuration:

- `SUPABASE_URL`
- `SUPABASE_KEY`

The `.env` file is excluded from Git using `.gitignore` to protect API credentials.

### Verification

Both tables were successfully created and verified in the Supabase Table Editor. Their columns and data types match the assignment requirements.


My Supabase project `python200` was successfully created and configured. I added the project URL and publishable API key to my local `.env` file, created the `weather_raw` and `weather_enriched` tables with the required columns and foreign key relationship, and disabled Row Level Security on both tables. I verified that both tables were created successfully in the Table Editor.


### Part B: Cloud Cost Analysis

I used the AWS Pricing Calculator to estimate the costs of two different cloud infrastructure scenarios in the US East (N. Virginia) region.

**Scenario A — Lightweight compute:** A t3.micro EC2 instance running 160 hours per month costs approximately **$1.66 per month** using On-Demand pricing.

**Scenario B — Heavy analytics workload:** The p3.2xlarge EC2 instance costs $2,233.80 per month, the RDS db.m5.large instance costs $181.59 per month, and 1 TB of S3 Standard storage costs $23.55 per month. The total estimated cost is **$2,438.94 per month**. The RDS estimate uses the calculator's default 100 GB storage setting.

The difference between the two scenarios was surprising. Scenario B costs approximately 1,469 times more than Scenario A, mainly because of the expensive GPU-powered EC2 instance. This demonstrates that GPU instances can be useful for demanding machine learning and analytics workloads, but they are not cost-effective for simple scripts or lightweight data processing tasks. Choosing infrastructure based on actual workload requirements is important for controlling cloud costs.

## Part B: AWS Pricing Calculator

## Project Video

(https://youtu.be/-p0Wy43tOTs)
