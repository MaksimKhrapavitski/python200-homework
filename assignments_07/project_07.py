from pathlib import Path
import os

import pandas as pd
from scipy.stats import pearsonr
from dotenv import load_dotenv
from smolagents import CodeAgent, OpenAIServerModel, tool

load_dotenv(Path(__file__).parent.parent / ".env")

api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise ValueError("OPENAI_API_KEY was not found in the .env file.")


# Global DataFrame shared by all tools
df = None

DATA_DIR = Path(__file__).parent / "happiness_project"


@tool
def load_happiness_data() -> dict:
    """Load and merge all yearly World Happiness CSV files.

    The tool reads CSV files from the happiness_project directory,
    converts their column names to a consistent format, adds the year
    from each filename, and combines all records into one DataFrame.

    Returns:
        dict: Contains the dataset shape, column names, and regional
        happiness trends grouped by year and region.
        Returns an error message if no CSV files are found.
    """
    global df

    column_names = {
        "Country": "country",
        "Regional indicator": "region",
        "Happiness score": "happiness_score",
        "Ladder score": "happiness_score",
        "GDP per capita": "gdp_per_capita",
    }

    frames = []

    for path in sorted(DATA_DIR.glob("world_happiness_*.csv")):
        year_df = pd.read_csv(path, sep=";", decimal=",")
        year_df = year_df.rename(columns=column_names)

        year_df["year"] = int(path.stem.split("_")[-1])

        frames.append(year_df)

    if not frames:
        return {"error": "No World Happiness CSV files found."}

    df = pd.concat(frames, ignore_index=True)

    regional_trends = (
        df.groupby(["year", "region"])["happiness_score"]
        .mean()
        .reset_index()
    )

    return {
        "shape": df.shape,
        "columns": df.columns.tolist(),
        "regional_trends": regional_trends.to_dict(orient="records")
    }

@tool
def summarize_column(column: str) -> dict:
    """Return descriptive statistics for a dataset column.

    Args:
        column: The name of the column to summarize.

    Returns:
        dict: Descriptive statistics including count, mean, standard
        deviation, minimum, maximum, and quartiles. Returns an error
        if the dataset is not loaded or the column does not exist.
    """
    if df is None:
        return {"error": "Dataset is not loaded."}

    if column not in df.columns:
        return {"error": f"Column '{column}' was not found."}

    return df[column].describe().to_dict()

@tool
def compute_correlation(col1: str, col2: str) -> dict:
    """Compute the Pearson correlation between two numeric columns.

    Args:
        col1: The name of the first numeric column.
        col2: The name of the second numeric column.

    Returns:
        dict: Contains both column names, the Pearson correlation
        coefficient, and the p-value, rounded to four decimal places.
        Returns an error if the dataset or columns are invalid.
    """
    if df is None:
        return {"error": "Dataset is not loaded."}

    if col1 not in df.columns or col2 not in df.columns:
        return {"error": "One or both columns were not found."}

    if not pd.api.types.is_numeric_dtype(df[col1]):
        return {"error": f"Column '{col1}' must be numeric."}

    if not pd.api.types.is_numeric_dtype(df[col2]):
        return {"error": f"Column '{col2}' must be numeric."}

    valid_data = df[[col1, col2]].dropna()

    if len(valid_data) < 2:
        return {"error": "Not enough valid data to calculate correlation."}

    pearson_r, p_value = pearsonr(
        valid_data[col1],
        valid_data[col2]
    )

    return {
        "col1": col1,
        "col2": col2,
        "pearson_r": round(float(pearson_r), 4),
        "p_value": round(float(p_value), 4)
    }

@tool
def get_top_n_countries(
    column: str,
    year: int,
    n: int = 5
) -> dict:
    """Return the top N countries ranked by a column for a given year.

    Args:
        column: The numeric column used to rank countries.
        year: The year to filter the dataset by.
        n: The number of top countries to return. Defaults to 5.

    Returns:
        dict: Contains a list of countries and their values, ranked
        in descending order. Returns an error for invalid input.
    """
    if df is None:
        return {"error": "Dataset is not loaded."}

    if column not in df.columns:
        return {"error": f"Column '{column}' was not found."}

    if "country" not in df.columns or "year" not in df.columns:
        return {"error": "Required country or year column is missing."}

    if not pd.api.types.is_numeric_dtype(df[column]):
        return {"error": f"Column '{column}' must be numeric."}

    if not isinstance(n, int) or n < 1:
        return {"error": "n must be a positive integer."}

    year_data = df[df["year"] == year]

    if year_data.empty:
        return {"error": f"No data found for year {year}."}

    top_countries = (
        year_data[["country", column]]
        .dropna()
        .sort_values(by=column, ascending=False)
        .head(n)
    )

    return {
        "results": top_countries.to_dict(orient="records")
    }

model = OpenAIServerModel(
    api_key=api_key,
    model_id="gpt-4o-mini"
)

SYSTEM_PROMPT = """
You are a data analyst assistant for the World Happiness dataset.

You have access to tools for loading data, summarizing columns,
computing correlations, and ranking countries.

IMPORTANT RULES:
1. Always use available tools when they can answer the question.
2. Write Python code only when a task requires custom analysis or plotting.
3. When writing Python code, always follow the required CodeAgent format.
4. Do not provide plain text instead of executable code when code is required.
5. Do not recreate a DataFrame from a dictionary unless necessary.
6. The load_happiness_data tool returns a dictionary containing:
   - shape
   - columns
   - regional_trends
7. Each regional_trends record contains:
   - year
   - region
   - happiness_score

Be concise and student-friendly.
"""

agent = CodeAgent(
    tools=[
        load_happiness_data,
        summarize_column,
        compute_correlation,
        get_top_n_countries
    ],
    model=model,
    instructions=SYSTEM_PROMPT,
    additional_authorized_imports=[
        "pandas",
        "matplotlib.pyplot",
        "scipy.stats"
    ],
    max_steps=8,
)



if __name__ == "__main__":
    print("World Happiness Agent created successfully!")

    OUTPUT_DIR = Path(__file__).parent / "outputs"
    OUTPUT_DIR.mkdir(exist_ok=True)

    # Task 3: Run Guided Queries
    queries = [
        "Load the happiness data and tell me its shape and column names.",
        "Summarize the happiness_score column.",
        "What is the correlation between gdp_per_capita and happiness_score? Is it statistically significant?",
        "Show me the top 5 happiest countries in 2020.",
        "Plot happiness_score over the years as a line chart, with one line per region. Save the plot to outputs/happiness_by_region.png.",
    ]

    for query in queries:
        print(f"\n--- Query: {query} ---")
        response = agent.run(query, reset=False)
        print(response)

    # Task 4: Your Own Questions

    # My query 1: Use a predefined tool
    my_query_1 = (
        "Summarize the gdp_per_capita column and explain "
        "what the mean and standard deviation tell us."
    )
    response_1 = agent.run(my_query_1, reset=False)
    print("\n--- My Query 1 ---")
    print(response_1)

    # Comment: This query triggered the summarize_column tool.

    # My query 2: Require custom Python code
    my_query_2 = (
        "Using the regional happiness trends, calculate the change "
        "in average happiness_score for each region between 2015 and 2024. "
        "Rank the regions by their increase and display the top 3 regions. "
        "Write Python code to perform this analysis."
    )
    response_2 = agent.run(my_query_2, reset=False)
    print("\n--- My Query 2 ---")
    print(response_2)

    # Comment: This query triggered Python code generation.



# --- Reflection ---
# 1. The agent used the compute_correlation tool to calculate
#    the Pearson correlation coefficient and p-value between
#    GDP per capita and happiness score. The correlation was
#    positive (r = 0.6313), indicating a fairly strong positive
#    relationship. The p-value was displayed as 0.0 after
#    rounding, showing that the relationship was statistically
#    significant.
#
# 2. One thing that surprised me was the CodeAgent's ability to
#    write its own Python code for more complex analysis.
#    For example, in Task 4, it compared happiness scores between
#    2015 and 2024, calculated the changes for each region,
#    and identified the top three regions with the largest increases.
#
# 3. An additional tool that would make this agent more useful
#    is a tool for comparing countries over multiple years.
#    It could show how a country's happiness score and GDP per capita
#    changed over time. This would help answer questions about
#    long-term trends and changes in individual countries.