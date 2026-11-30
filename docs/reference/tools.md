# Tools & Registry Reference

This section documents how tools are defined, registered, and executed—via the `@tool` decorator (`FunctionTool`), `BaseTool` subclassing, `ToolRegistry`, and built-in domain tools.

---

## Quick Usage Examples

### Function Tools with `@tool`

`@tool` turns any sync or async function into a `FunctionTool`, automatically inferring its JSON Schema from type hints and Google-style docstrings. Adding a `context: ToolExecutionContext` parameter injects session context without exposing it to the LLM:

```python
from typing import Optional
from edgevoiceai import ToolExecutionContext, ToolRegistry, tool

@tool(prompt_instruction="Confirm city name briefly if ambiguous.")
async def get_weather(
    city: str,
    unit: Optional[str] = "celsius",
    context: ToolExecutionContext = None,  # auto-injected, hidden from LLM schema
) -> dict:
    """Looks up current weather for a city.

    Args:
        city: City name to check weather for.
        unit: Temperature unit ('celsius' or 'fahrenheit').
    """
    return {"city": city, "temp": 27, "unit": unit, "session": context.session_id}

# ToolRegistry accepts plain callables, FunctionTool, and BaseTool instances alike
registry = ToolRegistry([get_weather])
```

### Custom `BaseTool` & Built-in Tools

Use `BaseTool` when you want full manual control over schema, `prompt_instruction`, and `ToolResult` (`jit_instruction`, `client_event`, `queued_audio_url`), or configure built-in tools like `SensorTelemetryTool`:

```python
from edgevoiceai import SensorTelemetryTool

sensor_tool = SensorTelemetryTool(
    name="read_environment",
    description="Reads room temperature and humidity.",
    parameters_schema={"type": "OBJECT", "properties": {}},
    reader_func=lambda: {"temp_c": 24.5, "humidity_pct": 52.0, "status": "success"},
)
```

---

## `@tool` Decorator & `FunctionTool`

::: edgevoiceai.tools.decorator
    options:
      show_root_heading: true
      members:
        - tool
        - FunctionTool

---

## BaseTool & Context

::: edgevoiceai.tools.base
    options:
      show_root_heading: true
      members:
        - BaseTool
        - ToolExecutionContext
        - ToolResult

---

## ToolRegistry

::: edgevoiceai.tools.registry
    options:
      show_root_heading: true
      members:
        - ToolRegistry

---

## Built-in Tools

### KnowledgeBaseTool

::: edgevoiceai.tools.rag_tool
    options:
      show_root_heading: true
      members:
        - KnowledgeBaseTool

### AudioPlaybackTool

::: edgevoiceai.tools.audio_tool
    options:
      show_root_heading: true
      members:
        - AudioPlaybackTool

### SensorTelemetryTool

::: edgevoiceai.tools.sensor_tool
    options:
      show_root_heading: true
      members:
        - SensorTelemetryTool

### TwoTurnConfirmationNotificationTool

::: edgevoiceai.tools.notification_tool
    options:
      show_root_heading: true
      members:
        - TwoTurnConfirmationNotificationTool
        - default_normalize_phone
