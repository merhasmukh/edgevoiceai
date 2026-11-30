# 5-Minute Quickstart Guide

This guide walks you through building your first full-duplex conversational voice assistant with `edgevoiceai`.

---

## 1. Prerequisites

- **Python**: `>= 3.10`
- **Google Gemini API Key**: [Get one from Google AI Studio](https://aistudio.google.com/)
- **Microphone & Speaker**: Built-in laptop audio, USB headset, or USB sound cards on Raspberry Pi.

---

## 2. Install

```bash
pip install edgevoiceai
```

> [!NOTE]
> `pyaudio` (the audio driver) is **optional** — only needed for the live microphone/speaker loop.
> Install it with `pip install "edgevoiceai[audio]"` or follow the platform steps below.

=== "macOS"
    ```bash
    brew install portaudio
    pip install "edgevoiceai[audio]"
    ```

=== "Linux / Raspberry Pi"
    ```bash
    sudo apt-get install -y portaudio19-dev libasound2-dev python3-pyaudio
    pip install "edgevoiceai[audio]"
    ```

=== "Windows"
    ```powershell
    pip install "edgevoiceai[audio]"
    ```

    !!! tip "Windows Python Version Notice"
        `PyAudio` provides official pre-compiled binary wheels for **Python 3.10, 3.11, and 3.12**.

        If using **Python 3.14+**, pre-built wheels are not yet available on PyPI, and pip will try to compile from source. If you encounter `Microsoft Visual C++ 14.0 or greater is required`:
        
        - **Option A (Recommended)**: Create your virtual environment with Python 3.11 or 3.12:
          ```powershell
          py -3.11 -m venv venv
          .\venv\Scripts\Activate.ps1
          pip install edgevoiceai
          ```
        - **Option B**: Install [Microsoft C++ Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/) and select *"Desktop development with C++"*.

---

## 3. Set your API key

```bash
# Option A: export in your terminal
export GEMINI_API_KEY="your-gemini-api-key-here"

# Option B: put it in a .env file in your project root (auto-loaded)
echo 'GEMINI_API_KEY="your-gemini-api-key-here"' > .env
```

`VoiceConfig` and `VoiceAgent` automatically read `GEMINI_API_KEY` (from environment variables or a local `.env` file), or you can pass `api_key="..."` directly.

---

## 4. Minimal example (5 lines)

```python
from edgevoiceai import VoiceAgent

agent = VoiceAgent(
    system_instruction="You are Aria, a friendly and concise voice assistant.",
)
agent.run()
```

That's it. `agent.run()` is a **synchronous** wrapper — press `Ctrl+C` to stop.

---

## 5. Adding tools with `@tool`

The `@tool` decorator converts any Python function into a tool — no schema writing required:

```python
from edgevoiceai import VoiceAgent, tool

@tool
async def book_appointment(service: str, date_time: str) -> str:
    """Books a customer appointment for a service and date.

    Args:
        service: The service type the user wants to book.
        date_time: The preferred date or time (e.g. 'tomorrow at 3 PM').
    """
    booking_id = "APT-992"
    return f"Appointment confirmed: {service} on {date_time}. Booking ID: {booking_id}."

agent = VoiceAgent(
    system_instruction=(
        "You are Aria, a courteous appointment booking assistant. "
        "Only book appointments when the user explicitly asks. "
        "Confirm in one spoken sentence."
    ),
    tools=[book_appointment],
    memory=True,
)

agent.run()
```

> [!TIP]
> The `@tool` decorator auto-infers `name`, `description`, and the full Gemini JSON schema from your type hints and Google-style docstring. No manual schema needed.

---

## 6. Classic `BaseTool` style (full control)

If you need explicit control over the schema or verbal instructions, subclass `BaseTool` directly:

```python
from edgevoiceai import BaseTool, ToolExecutionContext, ToolResult

class BookAppointmentTool(BaseTool):
    """Schedules a customer consultation appointment."""

    @property
    def name(self) -> str:
        return "book_appointment"

    @property
    def description(self) -> str:
        return "Books a customer appointment for a requested service and date."

    @property
    def parameters_schema(self) -> dict:
        return {
            "type": "OBJECT",
            "properties": {
                "service": {"type": "STRING", "description": "The service type requested."},
                "date_time": {"type": "STRING", "description": "Preferred date/time (e.g. 'tomorrow at 3 PM')."},
            },
            "required": ["service", "date_time"],
        }

    @property
    def prompt_instruction(self) -> str:
        return (
            "• APPOINTMENT BOOKING PROTOCOL (`book_appointment`):\n"
            "  1. Only invoke when the user explicitly requests to book.\n"
            "  2. Ask for day and service before booking.\n"
            "  3. Confirm in 1 concise spoken sentence."
        )

    async def execute(self, args: dict, context: ToolExecutionContext) -> ToolResult:
        service = args.get("service", "Consultation")
        date_time = args.get("date_time", "soon")
        return ToolResult(
            status="confirmed",
            message=f"Appointment for {service} on {date_time}. Booking ID: APT-992.",
            data={"booking_id": "APT-992", "service": service, "date_time": date_time},
        )
```

Then wire it up:

```python
from edgevoiceai import VoiceAgent, VoiceConfig, InMemoryMemoryStore

config = VoiceConfig(
    api_key="your-key",   # or omit — reads GEMINI_API_KEY env var
    model="gemini-3.1-flash-live-preview",
    voice="Puck",
    system_instruction="You are Aria, a courteous voice assistant.",
)

agent = VoiceAgent(
    config=config,
    tools=[BookAppointmentTool()],
    memory=InMemoryMemoryStore(),
)

agent.run()
```

---

## 7. How it works

| Step | What happens |
|---|---|
| **Dynamic prompt composition** | `ToolRegistry` aggregates every tool's `prompt_instruction` and injects it into Gemini's setup handshake automatically. |
| **Low-latency streaming** | `run_edge()` opens a native 16kHz mic stream. `VoiceActivityDetector` gates energy so short words like *"Yes"* are never clipped. |
| **Barge-in** | If the assistant is speaking and you start talking, the speaker buffer clears in <50 ms. |
| **Memory** | Each AI turn is recorded automatically. `memory.build_context_prompt()` injects known user facts into every session prompt. |

---

## 8. Run options

```python
# Sync (blocks current thread — simplest)
agent.run()

# Async (use inside an existing event loop)
await agent.run_edge(session_id="user_123")

# Stop from another thread or callback
agent.stop()
```

> [!TIP]
> **Full trace logging:** To write detailed debug logs to a rotating `edgevoice_logs.log` file, pass `log_file="edgevoice_logs.log"` to `VoiceAgent(...)`, call `enable_logging(level="DEBUG", log_file="edgevoice_logs.log")`, or set `export EDGEVOICEAI_LOG_FILE="edgevoice_logs.log"`.

---

## 9. Next steps

- **[Custom Tools & Prompt Templates](guides/custom-tools.md)** — `@tool` decorator, `BaseTool`, JIT instructions, 2-turn confirmation.
- **[RAG & Vector Stores](guides/rag-vector-stores.md)** — Index documents with `add_texts()` or `KnowledgeBaseTool.from_texts()`.
- **[Memory & Profiles](guides/memory-and-profiles.md)** — In-memory and SQLite stores, entity extraction.
- **[WhatsApp Notifications](guides/whatsapp-integration.md)** — Multi-gateway, 2-turn gate, phone normalization.
- **[Hardware Audio & Edge Routing](guides/hardware-audio.md)** — USB mics, I2S DACs, Raspberry Pi.
