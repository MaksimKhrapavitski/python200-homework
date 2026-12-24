
# ==========================================
# Week 10 Assignment
# Part 1: Warmup
# ==========================================


# ------------------------------------------
# ML vs. LLM in Pipelines
# ML/LLM Question 1
# ------------------------------------------

# The ML classifier produces a binary prediction:
# "good" or "skip", along with a probability score.
# It uses structured numerical weather data and a
# trained model to make consistent predictions.
#
# The LLM produces a one-sentence recommendation
# in natural language. It uses the weather conditions
# and the ML prediction to explain the result in a
# practical way.
#
# Swapping their roles would cause problems because
# the LLM is not a specialized trained classifier for
# this binary prediction task, while the ML model is
# not designed to generate natural language.
# Each tool is used for the task it handles best.


# ------------------------------------------
# ML vs. LLM in Pipelines
# ML/LLM Question 2
# ------------------------------------------

# 1. Converting a date string like "2023-07-04"
# to day-of-week:
# Use deterministic code because Python can perform
# this exact calendar conversion reliably.
#
# 2. Classifying a job posting as entry-level,
# mid-level, or senior based on freeform text:
# Use an LLM because it can understand and interpret
# unstructured natural language.
#
# 3. Predicting customer churn given 15 numeric
# features and a labeled training dataset:
# Use a trained ML model because it can learn patterns
# from structured numerical data and labeled examples.
#
# 4. Normalizing inconsistent city names:
# Use deterministic code because predefined mappings
# can convert known variations to canonical names.
#
# 5. Summing a column of revenue figures:
# Use deterministic code because summation is an
# exact mathematical operation.


# ------------------------------------------
# ML vs. LLM in Pipelines
# ML/LLM Question 3
# ------------------------------------------

# Incremental processing means processing only new
# records that have not already been processed.
#
# In this pipeline, we compare the dates in weather_raw
# with the dates already stored in weather_enriched.
# Records that have already been enriched are skipped.
#
# Incremental processing is important because it
# reduces unnecessary API calls, saves money, and
# makes the pipeline more efficient.
#
# If the script reprocessed all 365 records every time,
# it would make unnecessary LLM requests and increase
# API costs. It could also overwrite existing
# recommendations with new results, even when the
# original weather data had not changed.



# ==========================================
# Prompt Design
# ==========================================

# ------------------------------------------
# Prompt Question 1
# ------------------------------------------

# Alternative system prompt requesting exactly
# two sentences:
#
# "You are writing a running recommendation for a
# daily weather summary app. You will receive weather
# conditions for a single day and a machine learning
# prediction about whether the day is good for running.
# Write exactly two sentences. The first sentence must
# clearly state the prediction. The second sentence
# must explain the reasoning using the weather
# conditions. Do not use bullet points or headers."


# Validation logic would need to change from checking
# for exactly one sentence to checking for exactly
# two sentences. It should also verify that the first
# sentence states the prediction and the second
# sentence explains the reasoning.


# ------------------------------------------
# Prompt Question 2
# ------------------------------------------

import time


def call_with_retry(client, messages, max_retries=3):
    """
    Call the OpenAI API and retry if an exception occurs.

    max_retries is the number of retries after
    the initial attempt.
    """

    for attempt in range(max_retries + 1):
        try:
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=messages,
                max_tokens=100,
            )

            return response

        except Exception as e:
            print(f"API request failed: {e}")

            if attempt < max_retries:
                print("Retrying in 2 seconds...")
                time.sleep(2)

    print("All retry attempts failed.")
    return None


# In a production pipeline, I would use this function
# when making requests to an external API such as
# OpenAI. Temporary network problems, rate limits, or
# service interruptions can cause requests to fail.
# Retrying can help the pipeline recover without
# immediately stopping the entire process.
