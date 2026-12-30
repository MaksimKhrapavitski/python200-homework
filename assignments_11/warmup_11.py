# Prefect Question 1
#
# A @task is a function that performs an individual unit of work.
# Prefect can track its execution, log its status, retry it,
# and handle failures.
#
# A @flow is the main function that orchestrates and coordinates
# tasks, controlling the order in which they execute.
#
# I would not normally decorate a simple Celsius-to-Fahrenheit
# conversion function with @task because it is a pure, in-memory
# calculation with no I/O or external dependencies.
# It is simpler to keep it as a regular Python function.
# However, using @task could be useful if I needed Prefect
# to track or retry that calculation.

# Prefect Question 2

# @task(retries=3, retry_delay_seconds=30)


# Prefect Question 3
#
# I would open the failed flow run in the Prefect UI
# and select the transform task run.
#
# I would check the task logs and the state details
# to understand why the task failed.
# I would expect to find an error message, an exception
# type, and possibly a traceback showing which line
# of code caused the problem.
#
# Since transform failed, load_enriched did not run
# because it depends on the output of transform.
# I would use the error information to identify and fix
# the problem before running the pipeline again.


# Production Question 1
#
# The raise_for_status() method checks the HTTP response status.
# If the response contains a 4xx or 5xx status code,
# it raises an HTTPError exception.
#
# This is better than checking the status code and printing
# an error message because printing an error does not stop
# the task or notify Prefect that the task failed.
#
# If the API returns a 500 error, raise_for_status() raises
# an exception and the current task fails. Downstream tasks
# will not run because they depend on the failed task.
#
# If we only print an error message, the task may continue
# as if it succeeded, and downstream tasks may run with
# missing or invalid data.

# Production Question 2
#
# The upsert operation inserts a new record or updates
# an existing record when a conflict occurs.
#
# Using upsert with on_conflict="date" protects the pipeline
# from creating duplicate records for the same date.
# If the pipeline crashes and I run it again, existing dates
# will be updated instead of inserted again.
#
# If I used plain insert, the pipeline could try to insert
# dates that already exist in the database.
# This could cause duplicate key errors if date is unique,
# or create duplicate records if no unique constraint exists.

# Production Question 3

@task
def load_enriched(enrichment_records: list):
    get_run_logger().info(
        f"Upserted {len(enrichment_records)} enrichment records."
    )

# Production Question 4
#
# The incremental processing check makes the pipeline
# more efficient by processing only records that have
# not been enriched yet.
#
# It contributes to idempotency because already processed
# records are skipped when the pipeline runs again.
#
# If the check were removed, the ML and LLM steps would
# run on all 365 records every time.
# This would increase API costs and execution time.
#
# It could also lead to unnecessary updates or different
# recommendations for records that were already processed.
# Keeping the check helps avoid repeated work and makes
# pipeline runs more predictable.