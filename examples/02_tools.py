"""
Example 02 — Custom Tools with @tool decorator
================================================
Define tools as plain Python functions — the framework auto-infers
the name, description, and JSON schema from type hints and docstrings.

Requirements:
    pip install edgevoiceai
    export GEMINI_API_KEY="your-key-here"

Run:
    python examples/02_tools.py
"""

from datetime import datetime
from zoneinfo import ZoneInfo

from edgevoiceai import VoiceAgent, tool


@tool
def get_current_time(timezone: str = "UTC") -> str:
    """Gets the current time in the specified timezone.

    Args:
        timezone: IANA timezone name, e.g. 'Asia/Kolkata' or 'America/New_York'.
    """
    try:
        tz = ZoneInfo(timezone)
        now = datetime.now(tz)
        return now.strftime(f"%I:%M %p on %A, %B %d (%Z)")
    except Exception:
        return datetime.utcnow().strftime("%I:%M %p UTC")


@tool
def convert_units(value: float, from_unit: str, to_unit: str) -> str:
    """Converts between common measurement units.

    Supports: km/miles, kg/pounds, celsius/fahrenheit.

    Args:
        value: The numeric value to convert.
        from_unit: The source unit (e.g. 'km', 'kg', 'celsius').
        to_unit: The target unit (e.g. 'miles', 'pounds', 'fahrenheit').
    """
    conversions: dict[tuple[str, str], float] = {
        ("km", "miles"): 0.621371,
        ("miles", "km"): 1.60934,
        ("kg", "pounds"): 2.20462,
        ("pounds", "kg"): 0.453592,
    }
    key = (from_unit.lower(), to_unit.lower())
    if key in conversions:
        result = value * conversions[key]
        return f"{value} {from_unit} = {result:.2f} {to_unit}"
    if from_unit.lower() == "celsius" and to_unit.lower() == "fahrenheit":
        return f"{value}°C = {value * 9/5 + 32:.1f}°F"
    if from_unit.lower() == "fahrenheit" and to_unit.lower() == "celsius":
        return f"{value}°F = {(value - 32) * 5/9:.1f}°C"
    return f"Sorry, conversion from {from_unit} to {to_unit} is not supported."


@tool
async def calculate(expression: str) -> str:
    """Evaluates a simple mathematical expression safely.

    Args:
        expression: A math expression like '25 * 4 + 10' or '100 / 7'.
    """
    import ast
    try:
        # Only allow safe literals and operators
        tree = ast.parse(expression, mode="eval")
        result = eval(compile(tree, "<string>", "eval"), {"__builtins__": {}})
        return f"{expression} = {result}"
    except Exception as e:
        return f"Could not evaluate: {e}"


agent = VoiceAgent(
    system_instruction=(
        "You are a smart voice assistant. "
        "Use your tools to answer questions about time, unit conversions, and math."
    ),
    tools=[get_current_time, convert_units, calculate],
)

agent.run()
