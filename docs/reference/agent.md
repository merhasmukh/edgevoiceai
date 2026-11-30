# VoiceAgent & Configuration Reference

This section documents `VoiceConfig` (runtime configuration with automatic `GEMINI_API_KEY` lookup) and `VoiceAgent` (the full-duplex conversational orchestrator).

---

## Quick Usage Examples

### Zero-Boilerplate Initialization & Sync Run

For most apps, pass `system_instruction`, `tools`, and `memory=True` directly to `VoiceAgent`—no explicit `VoiceConfig` or `asyncio.run()` boilerplate needed:

```python
from edgevoiceai import VoiceAgent, tool

@tool
def get_time() -> str:
    """Returns the current local time."""
    from datetime import datetime
    return datetime.now().strftime("%I:%M %p")

# Reads GEMINI_API_KEY automatically from environment variables
agent = VoiceAgent(
    system_instruction="You are a concise, friendly voice assistant.",
    voice="Puck",
    tools=[get_time],
    memory=True,
)

# Register additional tools inline if needed
@agent.tool()
def ping() -> str:
    """Health check tool."""
    return "pong"

agent.run()  # Blocks until farewell or Ctrl+C
```

### Explicit `VoiceConfig` & Async Loop

When integrating into an existing async application (such as FastAPI) or customizing audio thresholds and device indices, construct `VoiceConfig` explicitly and `await agent.run_edge()`:

```python
import asyncio
from edgevoiceai import SQLiteMemoryStore, VoiceAgent, VoiceConfig

async def main() -> None:
    config = VoiceConfig(
        # api_key falls back to GEMINI_API_KEY env var when omitted
        model="gemini-3.1-flash-live-preview",
        voice="Aoede",
        system_instruction="You are a helpful support agent.",
        input_device="USB",
        interrupt_rms_threshold=2800,
    )
    agent = VoiceAgent(
        config=config,
        memory=SQLiteMemoryStore("sessions.db"),
    )
    agent.on_turn_complete = lambda text: print(f"AI: {text}")
    await agent.run_edge(session_id="customer_101")

asyncio.run(main())
```

### Tracing Everything to `edgevoice_logs.log`

By default `edgevoiceai` is silent on import (`NullHandler`). Opt into full rotating file + console tracing in one line, via `VoiceAgent`, or via environment variable:

```python
from edgevoiceai import VoiceAgent, enable_logging

# Option 1: explicit helper (5 MB rotating log, 3 backups)
enable_logging(level="DEBUG", log_file="edgevoice_logs.log")

# Option 2: directly on VoiceAgent (or set EDGEVOICEAI_LOG_FILE=edgevoice_logs.log)
agent = VoiceAgent(
    system_instruction="You are a helpful assistant.",
    log_file="edgevoice_logs.log",
)
```

---

## VoiceConfig

::: edgevoiceai.config
    options:
      show_root_heading: true
      members:
        - VoiceConfig

---

## Logging Helpers

::: edgevoiceai.logging_config
    options:
      show_root_heading: true
      members:
        - enable_logging
        - disable_logging

---

## VoiceAgent

::: edgevoiceai.agent
    options:
      show_root_heading: true
      members:
        - VoiceAgent
