# --- Lesson 02 ---
# Q1

def celsius_to_fahrenheit(celsius: float) -> str:
    """Convert a Celsius temperature to Fahrenheit and return it as a formatted string."""
    fahrenheit = (celsius * 9 / 5) + 32
    return f"{celsius}°C is {fahrenheit}°F"

celsius_tool = {
    "type": "function",
    "function": {
        "name": "celsius_to_fahrenheit",
        "description": "Convert a Celsius temperature to Fahrenheit.",
        "parameters": {
            "type": "object",
            "properties": {
                "celsius": {
                    "type": "number",
                    "description": "The temperature in degrees Celsius."
                }
            },
            "required": ["celsius"]
        }
    }
}

print(celsius_to_fahrenheit(0))
print(celsius_to_fahrenheit(100))
print(celsius_to_fahrenheit(-40))


# --- Lesson 02 ---
# Q2

# Prediction:
# 1. The agent will not trigger a tool call because
#    get_current_time cannot convert temperatures.
# 2. Only one API call will be made because no tool
#    execution and follow-up API call are needed.

from openai import OpenAI
from dotenv import load_dotenv
import os
import json
from pathlib import Path
import pandas as pd

from datetime import datetime
from scipy.stats import pearsonr
from smolagents import ToolCallingAgent, CodeAgent, OpenAIServerModel, tool

import os
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")

RESOURCES_DIR = Path("resources")

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def get_current_time() -> str:
    '''Return the current local time as a formatted string.'''
    return datetime.now().strftime('%Y-%m-%d %H:%M:%S')


tools = [
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "Returns the current local time as a string.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": []
            }
        }
    },
    celsius_tool
]


def run_agent(user_prompt: str) -> str:
    '''Run a minimal ReAct-style agent for a single user prompt.'''

    SYSTEM_PROMPT = '''You are a helpful assistant with access to two tools.
                     Use get_current_time whenever a user asks about the current time.
                     Use celsius_to_fahrenheit whenever a user asks to convert a specific
                     temperature from Celsius to Fahrenheit.'''
    
    # Step 1: start the conversation with system and user messages
    messages = [
        {'role': 'system', 'content': SYSTEM_PROMPT},
        {'role': 'user', 'content': user_prompt},
    ]

    # Step 2: first API call - the model decides whether to call a tool
    first_response = client.chat.completions.create(
        model='gpt-4.1-mini',
        messages=messages,
        tools=tools,
        tool_choice='auto',  # model chooses whether to use a tool
    )

    print("First response received from model...")
    first_message = first_response.choices[0].message
    print(first_message)

    # Record what the model said so far
    messages.append(
        {
            'role': 'assistant',
            'content': first_message.content,
            'tool_calls': first_message.tool_calls,
        }
    )

    # Step 3: check if the model requested any tools
    if first_message.tool_calls:
        print("Agentic mode engaged...")
        for tool_call in first_message.tool_calls:
            function_name = tool_call.function.name
            # In this example we only have one tool: get_current_time
            if function_name == 'get_current_time':
                tool_result = get_current_time()

            elif function_name == 'celsius_to_fahrenheit':
                arguments = json.loads(tool_call.function.arguments)
                celsius = arguments['celsius']
                tool_result = celsius_to_fahrenheit(celsius)

            else:
                tool_result = f'Error: unknown tool {function_name}.'

            # Print for debugging so we can see what happened
            print('Tool called:', function_name)
            print('Tool result:', tool_result)

            # Step 3b: append the tool output so the model can see it
            messages.append(
                {
                    'role': 'tool',
                    'tool_call_id': tool_call.id,
                    'name': function_name,
                    'content': tool_result,
                }
            )

        # Step 4: second API call - model sees the tool result and gives final answer
        second_response = client.chat.completions.create(
            model='gpt-4.1-mini',
            messages=messages,
        )
        print("Second response received from model...")
        final_message = second_response.choices[0].message
        print(final_message)

        return final_message.content or ''
    else:
        print("No tools needed....")

    # If there were no tool calls, the first response was already the final answer
    return first_message.content or ''

response = run_agent("Convert 100 degrees Celsius to Fahrenheit")
print("Response:", response)

# The agent should not call get_current_time.
# It should answer directly using its own knowledge.

# --- Lesson 02 ---
# Q3

response_a = run_agent("What is 37 degrees Celsius in Fahrenheit?")
print("Response A:", response_a)

# The agent should call celsius_to_fahrenheit because
# the user asks for a specific temperature conversion.

response_b = run_agent("What is the boiling point of water in plain English?")
print("Response B:", response_b)

# The agent may answer directly without a tool because
# this is a general knowledge question, not a request
# to perform a specific conversion.


# Q4

class CsvManager:
    def __init__(self, resources_dir: Path):
        self.resources_dir = resources_dir
        self.df = None
        self.csv_name = None

    # --- Small internal helpers --------------------------------------

    def _normalize_csv_name(self, filename: str) -> str:
        if not filename.lower().endswith(".csv"):
            return filename + ".csv"
        return filename

    def _available_csv_files(self) -> list[str]:
        if not self.resources_dir.exists():
            return []
        return sorted(
            [
                p.name
                for p in self.resources_dir.iterdir()
                if p.is_file() and p.suffix.lower() == ".csv"
            ]
        )

    def _ensure_loaded(self):
        if self.df is None:
            files = self._available_csv_files()
            example = files[0] if files else "your_file.csv"
            return {
                "error": (
                    "No CSV is loaded yet. First load one from resources/. "
                    f"For example: load_csv '{example}'."
                )
            }
        return None

    # --- Tools (public methods) --------------------------------------

    def list_csv_files(self):
        """
        List available CSV files in resources/.
        """
        files = self._available_csv_files()
        if not files:
            return {
                "message": (
                    "No CSV files found in resources/. "
                    "Create a resources/ folder and put one or more .csv files inside it."
                ),
                "files": [],
            }
        return {"files": files}

    def load_csv(self, filename: str):
        """
        Load a CSV file from resources/ and make it the active dataset.

        filename can be "bike_commute" or "bike_commute.csv".
        """
        filename = self._normalize_csv_name(filename)
        path = self.resources_dir / filename

        if not path.exists():
            return {
                "error": f"Could not find '{filename}' in resources/.",
                "available_files": self._available_csv_files(),
            }

        self.df = pd.read_csv(path)
        self.csv_name = filename

        return {
            "message": f"Loaded {filename} with shape {self.df.shape}.",
            "columns": self.df.columns.tolist(),
        }

    def get_columns(self):
        """
        Return column names for the currently loaded CSV.
        """
        error = self._ensure_loaded()
        if error:
            return error
        return self.df.columns.tolist()

    def summarize_columns(self, columns: list[str] | None = None):
        """
        Return basic summary stats for one or more columns.

        If columns is None, summarize all columns.
        Uses pandas.describe(include="all") to stay simple and readable.
        """
        error = self._ensure_loaded()
        if error:
            return error

        if columns is None:
            data = self.df
        else:
            missing = [c for c in columns if c not in self.df.columns]
            if missing:
                return {"error": f"These columns are not in the data: {missing}"}
            data = self.df[columns]

        summary = data.describe(include="all").transpose().round(3)
        return summary.to_dict()

    def describe_column(self, column: str):
        """
        Simple summary for a single column using pandas.describe().
        """
        error = self._ensure_loaded()
        if error:
            return error

        if column not in self.df.columns:
            return {"error": f"'{column}' is not a column. Options: {self.df.columns.tolist()}"}

        s = self.df[column]
        summary = s.describe().to_dict()

        cleaned = {}
        for key, value in summary.items():
            if isinstance(value, (int, float)):
                cleaned[key] = round(value, 3)
            else:
                cleaned[key] = value

        return cleaned

    def plot_data(
        self,
        y: str,
        x: str | None = None,
        plot_type: str = "line",
        color: str | None = None
    ):
        import matplotlib.pyplot as plt

        """
        Plot from the active CSV.

        - If x is None: plot y vs row index.
        - If x is provided: plot y vs x.
        - Color is optional.
        """
        error = self._ensure_loaded()
        if error:
            return error

        if plot_type not in ["scatter", "line"]:
            return "Error: I can only do 'scatter' or 'line'."

        if y not in self.df.columns:
            return f"Error: column '{y}' is not in {self.df.columns.tolist()}"

        if x == y:
            x = None

        if plot_type == "scatter" and x is None:
            return "Error: scatter plots need both x and y columns."

        title_csv = self.csv_name or "current CSV"

        if x is None:
            ax = self.df[y].plot(kind="line", color=color)
            ax.set_title(f"{title_csv} | Line plot: {y} vs row index")
            plt.show()
            return f"Plotted {y} vs row index as a line plot."

        if x not in self.df.columns:
            return f"Error: column '{x}' is not in {self.df.columns.tolist()}"

        ax = self.df.plot(
            x=x,
            y=y,
            kind=plot_type,
            color=color
        )

        ax.set_title(f"{title_csv} | {plot_type.title()} plot: {y} vs {x}")
        plt.show()

        return f"Plotted {y} vs {x} as a {plot_type}."

    def compute_correlation(self, col1: str, col2: str):
        """
        Compute the Pearson correlation between two columns in the loaded DataFrame.
        Returns the correlation coefficient and p-value.
        """
        error = self._ensure_loaded()
        if error:
            return {"error": "No CSV is loaded."}

        if col1 not in self.df.columns:
            return {"error": f"Column '{col1}' not found."}

        if col2 not in self.df.columns:
            return {"error": f"Column '{col2}' not found."}

        pearson_r, p_value = pearsonr(self.df[col1], self.df[col2])

        return {
            "col1": col1,
            "col2": col2,
            "pearson_r": round(float(pearson_r), 4),
            "p_value": round(float(p_value), 4)
        }

print("Class defined")


csv_backend = CsvManager(RESOURCES_DIR)
csv_manager = csv_backend

node_tools = {
    "list_csv_files": csv_backend.list_csv_files,
    "load_csv": csv_backend.load_csv,
    "get_columns": csv_backend.get_columns,
    "summarize_columns": csv_backend.summarize_columns,
    "describe_column": csv_backend.describe_column,
    "plot_data": csv_backend.plot_data,
    "compute_correlation": csv_backend.compute_correlation,
}

tools_schema = [
    {
        "type": "function",
        "function": {
            "name": "list_csv_files",
            "description": "List available CSV files in the resources/ folder.",
        },
    },
    {
        "type": "function",
        "function": {
            "name": "load_csv",
            "description": "Load a CSV file from the resources/ folder and make it the active dataset.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {
                        "type": "string",
                        "description": "CSV filename in resources/, e.g. 'bike_commute.csv'.",
                    }
                },
                "required": ["filename"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_columns",
            "description": "Get the column names of the currently loaded CSV.",
        },
    },
    {
        "type": "function",
        "function": {
            "name": "summarize_columns",
            "description": "Show basic summary statistics for columns (uses pandas.describe).",
            "parameters": {
                "type": "object",
                "properties": {
                    "columns": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional list of column names. If omitted, summarize all columns.",
                    }
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "describe_column",
            "description": "Show basic summary statistics for a single column (uses pandas.describe).",
            "parameters": {
                "type": "object",
                "properties": {
                    "column": {
                        "type": "string",
                        "description": "Column name to describe.",
                    }
                },
                "required": ["column"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "plot_data",
            "description": "Plot data from the active CSV. If only y is provided, plot y vs row index.",
            "parameters": {
                "type": "object",
                "properties": {
                    "y": {"type": "string", "description": "Column name for y-axis."},
                    "x": {"type": "string", "description": "Optional column name for x-axis."},
                    "plot_type": {
                        "type": "string",
                        "enum": ["scatter", "line"],
                        "description": "Type of plot to create.",
                    },
                    "color": {
                        "type": "string",
                        "description": "Optional Matplotlib color for the plotted data, such as 'green' or '#2ca02c'.",
                    },
                },
                "required": ["y"],
            },
        },
    },
        {
        "type": "function",
        "function": {
            "name": "compute_correlation",
            "description": "Compute the Pearson correlation coefficient and p-value between two columns in the active CSV.",
            "parameters": {
                "type": "object",
                "properties": {
                    "col1": {
                        "type": "string",
                        "description": "First column name."
                    },
                    "col2": {
                        "type": "string",
                        "description": "Second column name."
                    }
                },
                "required": ["col1", "col2"]
            }
        }
    },
]

def run_agent_cycle(messages, user_text, max_tool_rounds=5):
    """
    Run through one react-agent loop using a simple tool-using agent.
    `messages` parameter will usually just contain a system prompt, 
    and then user text will be appended.  

    The loop has three main steps:

    REASON:
      - Call the model with the conversation so far.
      - The model either replies normally, or asks to call a tool from tool set.

    ACT:
      - If tools are requested, run the Python functions

    OBSERVE:
      - Append each requested tool result back into the LLMs conversation history.
      - On the next iteration, the model reads those tool call results and determines
        whether it has reached the goal.

    Stop condition:
      - If the model returns an assistant message with no tool calls, this is the 
        final answer for this react cycle, this implies that reasoning alone without 
        tool calls was enough.  
      - max_tool_rounds is a safety cap to prevent infinite loops.
    """
    messages.append({"role": "user", "content": user_text})

    def observe_tool_result(tool_call_id, result):
        """
        Return a tool's return value as a message that can be appended to the
        LLMs conversation history. The model will read this tool output on the next
        REASON step.
        """
        content = json.dumps(result, default=str) if not isinstance(result, str) else result
        tool_message = {"role": "tool",
                        "tool_call_id": tool_call_id,
                        "content": content,}
        return tool_message

    for loop_idx in range(max_tool_rounds):
        # REASON: call the model
        # Here it will make use of any previous tool outputs it appended ("observed")
        response = client.chat.completions.create(
            model="gpt-4.1-mini",
            messages=messages,
            tools=tools_schema,
        )

        msg = response.choices[0].message

        # Append the assistant message to the conversation history.
        # Use a plain dict so `messages` stays simple and inspectable.
        assistant_entry = {"role": "assistant", "content": msg.content}
        if msg.tool_calls:
            assistant_entry["tool_calls"] = [tc.model_dump() for tc in msg.tool_calls]
        messages.append(assistant_entry)

        # No tool calls means the model is answering directly.
        if not msg.tool_calls:
            return msg.content 

        # ACT + OBSERVE: run each tool call, then append its result.
        # Note there may be multiple tool calls
        for tool_call in msg.tool_calls:
            name = tool_call.function.name
            tool_args = json.loads(tool_call.function.arguments or "{}")

            print(f"ACT: {name}({tool_args})")

            fn = node_tools.get(name)
            if fn is None:
                result = {"error": f"Tool '{name}' not found."}
            else:
                try:
                    result = fn(**tool_args) if tool_args else fn()
                except Exception as e:
                    print(f"Tool error in {name}: {type(e).__name__}: {e}")
                    result = {"error": f"Tool '{name}' failed: {type(e).__name__}: {e}"}
                    
            # OBSERVE: append the tool result back into the conversation history.
            messages.append(observe_tool_result(tool_call.id, result))
            
            # After we appending information about all tool outputs, we loop back and REASON again.

    return "I hit the tool-round limit. Try a simpler request."

SYSTEM_PROMPT = (
    "You are a small data assistant for CSV files stored in resources/. "
    "Use the available tools to do any data work (do not guess). "
    "If no CSV is loaded yet, load one first (or list available CSV files). "
    "Keep answers short and student-friendly."
)

# --- Lesson 03 ---
# Q5

messages = [{"role": "system", "content": SYSTEM_PROMPT}]

result = run_agent_cycle(
    messages,
    "Load bike_commute.csv and compute the correlation between avg_traffic_density and avg_speed_kmh."
)

print(result)

# --- Lesson 03 ---
# Q6

# system: instructions that define the agent's behavior
# user: the user's request
# assistant: the model's responses and tool calls
# tool: results returned by Python functions

print(json.dumps(messages, indent=2, default=str))

# Q7

@tool
def compute_correlation(col1: str, col2: str) -> dict:
    """
    Compute the Pearson correlation between two columns in the loaded CSV.

    Args:
        col1: The name of the first column.
        col2: The name of the second column.

    Returns:
        A dictionary containing the column names, Pearson correlation
        coefficient, and p-value.
    """
    return csv_manager.compute_correlation(col1, col2)


print(compute_correlation.description)

# Q7 Reflection:
# In Q4, I manually created a JSON schema describing the tool's name,
# parameters, types, and descriptions.
# smolagents generates the tool description and parameter schema
# automatically from the function name, type hints, and docstring.
# To generate a good description, the developer must provide clear
# function names, accurate type hints, and detailed docstrings
# explaining each parameter and the return value.

# ==========================================
# Q8: Create ToolCallingAgent and CodeAgent
# ==========================================

@tool
def list_csv_files() -> list:
    """List all CSV files available in the resources directory."""
    return csv_manager.list_csv_files()


@tool
def load_csv(filename: str) -> dict:
    """
    Load a CSV file from the resources directory.

    Args:
        filename: The name of the CSV file to load.
    """
    return csv_manager.load_csv(filename)


@tool
def get_columns() -> list:
    """Return the column names from the currently loaded CSV."""
    return csv_manager.get_columns()


@tool
def summarize_columns(columns: list[str] | None = None) -> dict:
    """
    Summarize selected columns or all columns in the loaded CSV.

    Args:
        columns: Optional list of column names to summarize.
    """
    return csv_manager.summarize_columns(columns)


@tool
def describe_column(column: str) -> dict:
    """
    Describe a column in the loaded CSV.

    Args:
        column: The name of the column to describe.
    """
    return csv_manager.describe_column(column)


@tool
def plot_data(
    y: str,
    x: str | None = None,
    plot_type: str = "line",
    color: str | None = None
) -> str:
    """
    Create a line or scatter plot using columns from the loaded CSV.

    Args:
        y: The column to plot on the y-axis.
        x: Optional column to plot on the x-axis.
        plot_type: Type of plot, either line or scatter.
        color: Optional color for the plot.
    """
    return csv_manager.plot_data(y, x, plot_type, color)

TOOLS = [
    list_csv_files,
    load_csv,
    get_columns,
    summarize_columns,
    describe_column,
    plot_data,
    compute_correlation,
]

# Create the model
model = OpenAIServerModel(
    api_key=api_key,
    model_id="gpt-4o-mini"
)


# Instructions for CodeAgent
CODE_INSTRUCTIONS = (
    "You are a data analysis assistant. "
    "Use available tools for simple tasks. "
    "If a tool does not support a requested customization, "
    "write and execute custom Python code when appropriate. "
    "For example, if a user requests a specific plot color, "
    "use matplotlib directly or pass the color argument "
    "to plot_data if available. "
    "Do not claim that an action was completed unless it was successful."
    "Create the requested plot only once. "
    "Do not retry plotting if the GUI display fails. "
    "Do not save plots to temporary file paths. "
    "After creating the plot, provide a short confirmation."
)


# Create ToolCallingAgent
tool_agent = ToolCallingAgent(
    tools=TOOLS,
    model=model,
    instructions=SYSTEM_PROMPT
)


# Create CodeAgent
code_agent = CodeAgent(
    tools=TOOLS,
    model=model,
    instructions=CODE_INSTRUCTIONS,
    additional_authorized_imports=[
        "pandas",
        "matplotlib.pyplot",
        "numpy"
    ],
    max_steps=8
)

prompt = (
    "Load bike_commute.csv. "
    "Create a scatter plot of avg_heart_rate vs duration_min "
    "with green dots. "
    "You have access to csv_manager, which is an instance of CsvManager. "
    "The loaded pandas DataFrame is stored in csv_manager.df. "
    "Use csv_manager.df to access the actual data. "
    "Do not use csv_manager.data or data_array(). "
    "Do not use the plot_data tool for this plot. "
    "Use matplotlib.pyplot directly to create the scatter plot."
)

response_tool = tool_agent.run(prompt)

response_code = code_agent.run(
    prompt,
    additional_args={"csv_manager": csv_manager}
)

print("\n--- ToolCallingAgent response ---")
print(response_tool)

print("\n--- CodeAgent response ---")
print(response_code)

# Q8 Reflection:
#
# Both agents successfully created a scatter plot of avg_heart_rate
# vs duration_min with green dots, but they used different approaches.
#
# The ToolCallingAgent used the predefined plot_data tool.
# After adding an optional color parameter to the tool, it was able
# to create the scatter plot with green dots by passing color="green".
#
# The CodeAgent accessed the DataFrame through csv_manager.df
# and wrote its own Matplotlib code to create the scatter plot.
# It also successfully created a plot with green dots.
#
# This comparison shows that ToolCallingAgent is useful for tasks
# that can be completed with predefined tools. CodeAgent is more
# flexible because it can write custom code and perform operations
# that may not be supported by existing tools.
#
# However, CodeAgent may encounter execution errors, especially
# when working with graphical interfaces or external libraries.

# Q9.1:
# ToolCallingAgent would be better for a predictable task such as
# loading a CSV file and calculating summary statistics.
# It can use predefined tools to complete the task reliably
# without writing additional code.

# Q9.2:
# One risk of using CodeAgent is that it generates and executes
# its own code. The generated code may contain bugs, make incorrect
# assumptions, or perform unintended operations.
# Therefore, its execution should be monitored and controlled.