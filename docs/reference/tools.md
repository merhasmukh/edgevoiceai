# Tools & Registry Reference

This section documents the tool abstraction layer, execution context, tool result payloads, the `@tool` decorator, `FunctionTool`, and the tool registry.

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
