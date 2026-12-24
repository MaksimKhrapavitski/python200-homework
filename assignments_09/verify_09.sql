-- Query 1: Row count and date range

SELECT
    COUNT(*) AS total_rows,
    MIN(date) AS earliest_date,
    MAX(date) AS latest_date
FROM weather_raw;

-- Query 2: Count rows with missing weather values

SELECT COUNT(*) AS rows_with_missing_values
FROM weather_raw
WHERE temperature_2m_max IS NULL
   OR temperature_2m_min IS NULL
   OR precipitation_sum IS NULL
   OR wind_speed_10m_max IS NULL;

-- Query 1 Result:
-- total_rows | earliest_date | latest_date
-- 366        | 2023-01-01    | 2026-12-17

-- Query 2 Result:
-- rows_with_missing_values
-- 0

-- Final observations:
-- SQL results match the Python verification results.
-- The table contains 366 records:
-- 365 daily weather records from 2023
-- and 1 additional test record from Warmup CRUD Question 1.
-- The earliest date is 2023-01-01.
-- The latest date is 2026-12-17 because of the additional test record.
-- There are no missing values in the four weather columns.