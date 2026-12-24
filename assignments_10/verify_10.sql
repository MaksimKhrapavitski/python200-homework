
-- Query 1: Find dates missing from weather_enriched

SELECT raw.date
FROM weather_raw AS raw
LEFT JOIN weather_enriched AS enriched
    ON raw.date = enriched.date
WHERE enriched.date IS NULL
ORDER BY raw.date;

-- BEFORE running transform_10.py:
-- Rows returned: 366
-- First date: 2023-01-01
-- Last date: 2026-12-17

-- AFTER running transform_10.py:
-- Rows returned: 0
-- No dates remain without enrichment.

-- Query 2: Count good and not-good days

SELECT
    good_for_running,
    COUNT(*) AS total_days
FROM public.weather_enriched
GROUP BY good_for_running
ORDER BY good_for_running DESC;

-- Query 2 results:
-- TRUE (good for running): 144
-- FALSE (not good for running): 222
-- Total records: 366

-- Reflection:
-- Before the transformation, all 366 dates were missing
-- from weather_enriched. After running the pipeline,
-- all dates were successfully enriched and loaded.
-- The SQL counts match the Python classification results:
-- 144 good days and 222 not-good days.
