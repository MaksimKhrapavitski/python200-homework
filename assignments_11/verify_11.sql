-- Assignment 11: Verify ETL pipeline results

-- Query 1: Count raw weather records
SELECT
    COUNT(*) AS total_raw_records,
    MIN(date) AS first_date,
    MAX(date) AS last_date
FROM weather_raw;

-- Result:
-- total_raw_records: 366
-- first_date: 2023-01-01
-- last_date: 2026-12-17


-- Query 2: Count enriched weather records
SELECT
    COUNT(*) AS total_enriched_records,
    MIN(date) AS first_date,
    MAX(date) AS last_date
FROM weather_enriched;

-- Result:
-- total_enriched_records: 366
-- first_date: 2023-01-01
-- last_date: 2026-12-17


-- Query 3: Check whether any raw records are missing enrichment
SELECT
    COUNT(*) AS missing_enrichment_records
FROM weather_raw AS raw
LEFT JOIN weather_enriched AS enriched
    ON raw.date = enriched.date
WHERE enriched.date IS NULL;

-- Result:
-- missing_enrichment_records: 0


-- Query 4: Check running recommendations
SELECT
    good_for_running,
    COUNT(*) AS total_days
FROM weather_enriched
GROUP BY good_for_running
ORDER BY good_for_running;

-- Result:
-- false: 222 days
-- true: 144 days
-- Total: 366 days