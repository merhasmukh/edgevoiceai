# Examples

Complete, runnable examples located in the [`examples/`](https://github.com/merhasmukh/edgevoiceai/tree/main/examples) directory of the repository. Each example focuses on one capability so you can copy, tweak, and run it directly.

```bash
pip install "edgevoiceai[audio]"
export GEMINI_API_KEY="your-gemini-api-key-here"
# Or add GEMINI_API_KEY=... to a local .env file (auto-loaded)
```

---

## Overview

| Example | What it demonstrates | Source |
|---|---|---|
| **01. Hello Voice** | Minimal 5-line voice agent using `GEMINI_API_KEY` and `agent.run()` | `examples/01_hello_voice.py` |
| **02. Custom Tools** | `@tool` decorator on sync & async functions with auto-inferred schemas | `examples/02_tools.py` |
| **03. Memory** | In-memory (`memory=True`) vs persistent `SQLiteMemoryStore` | `examples/03_memory.py` |
| **04. RAG Knowledge Base** | Indexing plain texts with `retriever.add_texts()` + `retriever.as_tool()` | `examples/04_rag_knowledge_base.py` |
| **05. IoT Sensors** | Live hardware reading via `SensorTelemetryTool` + dynamic JIT instructions | `examples/05_sensor_iot.py` |
| **06. WhatsApp** | Auto-registered `WhatsAppConfig` with strict 2-turn verbal confirmation | `examples/06_whatsapp_notifications.py` |
| **07. Inline Tools** | `@agent.tool()` decorator sharing stateful app objects (shopping cart) | `examples/07_inline_tools.py` |
| **08. Guardrails** | Off-topic blocking (`TopicGuard`) and auto-goodbye (`FarewellDetector`) | `examples/08_guardrails.py` |
| **09. Full Agent** | Combining tools, RAG, SQLite memory, guardrails, and WhatsApp together | `examples/09_full_agent.py` |
| **10. Logging** | Opt-in rotating trace log (`edgevoice_logs.log`) & `enable_logging()` | `examples/10_logging.py` |

---

## 01. Hello Voice

The smallest working voice assistant. `VoiceAgent` automatically reads `GEMINI_API_KEY` from the environment, and `agent.run()` handles the asyncio event loop and `Ctrl+C` shutdown for you.

```python
from edgevoiceai import VoiceAgent

agent = VoiceAgent(
    system_instruction="You are a helpful, friendly voice assistant. Keep answers short.",
)

agent.run()
```

---

## 02. Custom Tools with `@tool`

Turn any sync or async Python function into a Gemini-callable tool. Parameter names, types, defaults (`required` vs optional), and Google-style `Args:` docstrings are converted into a JSON Schema automatically.

```python
from datetime import datetime
from zoneinfo import ZoneInfo
from edgevoiceai import VoiceAgent, tool

@tool
def get_current_time(timezone: str = "UTC") -> str:
    """Gets the current time in the specified timezone.

    Args:
        timezone: IANA timezone name, e.g. 'Asia/Kolkata' or 'America/New_York'.
    """
    return datetime.now(ZoneInfo(timezone)).strftime("%I:%M %p (%Z)")

agent = VoiceAgent(
    system_instruction="You are a helpful voice assistant.",
    tools=[get_current_time],
)
agent.run()
```

---

## 03. Conversation Memory

Pass `memory=True` for quick in-memory sessions, or pass `SQLiteMemoryStore(db_path=...)` so user profiles and dialogue history survive restarts.

```python
from edgevoiceai import SQLiteMemoryStore, VoiceAgent, tool

memory = SQLiteMemoryStore(db_path="conversation_history.db")

@tool
def remember_note(note: str) -> str:
    """Saves an important note the user wants to remember later."""
    return f"Got it! I've noted: '{note}'"

agent = VoiceAgent(
    system_instruction="You are a personal assistant with persistent memory.",
    tools=[remember_note],
    memory=memory,
)
agent.run()
```

---

## 04. RAG Knowledge Base

Give your agent factual domain knowledge without fine-tuning. `retriever.add_texts()` embeds and stores plain strings in one call, and `retriever.as_tool()` wraps the retriever in a `KnowledgeBaseTool` with no manual JSON schema required.

```python
import asyncio
import os
from edgevoiceai import GeminiEmbeddings, InMemoryVectorStore, RAGRetriever, VoiceAgent

async def main() -> None:
    embeddings = GeminiEmbeddings(api_key=os.environ.get("GEMINI_API_KEY", ""))
    retriever = RAGRetriever(embedding_model=embeddings, vector_store=InMemoryVectorStore())

    await retriever.add_texts(
        texts=[
            "Tomato plants need 6-8 hours of direct sunlight per day.",
            "Neem oil spray is an effective organic remedy for aphids.",
        ],
        titles=["Sunlight", "Organic Pest Control"],
    )

    kb_tool = retriever.as_tool(
        name="search_farming_knowledge",
        description="Searches expert tomato farming knowledge.",
    )

    agent = VoiceAgent(
        system_instruction="Always search the knowledge base before answering farming questions.",
        tools=[kb_tool],
    )
    await agent.run_edge()

asyncio.run(main())
```

> Inside an existing `async def main()`, call `await agent.run_edge()`. Use `agent.run()` only from synchronous top-level code.

---

## 05. IoT Sensor Integration

`SensorTelemetryTool` runs blocking hardware/GPIO reads in a worker thread (`asyncio.to_thread`) so audio streaming never stutters, and attaches turn-specific Just-In-Time guidance based on the live reading.

```python
from edgevoiceai import SensorTelemetryTool, VoiceAgent

def read_sensor() -> dict:
    # Replace with real I2C / Modbus / GPIO read
    return {"temperature_c": 36.2, "soil_moisture_pct": 24.0, "status": "success"}

def jit_advice(data: dict) -> str:
    if data.get("soil_moisture_pct", 100) < 30:
        return "Warn that soil is dry and recommend watering soon, in under 2 sentences."
    return "Report the sensor values clearly with units."

sensor_tool = SensorTelemetryTool(
    name="read_field_sensors",
    description="Reads live temperature and soil moisture from field sensors.",
    parameters_schema={"type": "OBJECT", "properties": {}},
    reader_func=read_sensor,
    jit_instruction_builder=jit_advice,
)

agent = VoiceAgent(
    system_instruction="Read the live sensors whenever asked about field conditions.",
    tools=[sensor_tool],
)
agent.run()
```

---

## 06. WhatsApp Notifications

Passing `whatsapp=WhatsAppConfig(...)` automatically registers `WhatsAppNotificationTool` along with its 2-turn verbal confirmation rule—ensuring the assistant confirms the phone number aloud before sending.

```python
import os
from edgevoiceai import VoiceAgent, WhatsAppConfig

agent = VoiceAgent(
    system_instruction="Confirm recipient and message content before sending WhatsApp messages.",
    whatsapp=WhatsAppConfig(
        token=os.environ.get("WHATSAPP_TOKEN", ""),
        phone_number_id=os.environ.get("WHATSAPP_PHONE_NUMBER_ID", ""),
    ),
    memory=True,
)
agent.run()
```

---

## 07. Inline Tools with `@agent.tool()`

Define and register tools directly on an existing `VoiceAgent` instance when your tools need direct access to local variables or shared application state.

```python
from edgevoiceai import VoiceAgent

shopping_cart: list[str] = []
agent = VoiceAgent(system_instruction="You are a shopping assistant.", memory=True)

@agent.tool()
def add_to_cart(item: str, quantity: int = 1) -> str:
    """Adds an item to the shopping cart."""
    shopping_cart.extend([item] * quantity)
    return f"Added {quantity}x {item}. Cart has {len(shopping_cart)} items."

@agent.tool()
def view_cart() -> str:
    """Lists all items currently in the cart."""
    return ", ".join(shopping_cart) if shopping_cart else "Your cart is empty."

agent.run()
```

---

## 08. Topic Guardrails & Farewell Detection

Use `TopicGuard` to restrict tools/queries to allowed keywords and `FarewellDetector` to cleanly conclude the voice loop when the user says goodbye.

```python
from edgevoiceai import FarewellDetector, TopicGuard, VoiceAgent

topic_guard = TopicGuard(
    domain_name="Cooking",
    allowed_keywords=["cooking", "recipes", "food", "ingredients", "kitchen"],
    default_rejection_message="I can only help with cooking and recipe questions.",
)

farewell_detector = FarewellDetector(
    farewell_phrases=["goodbye", "bye", "that's all", "exit"],
    gratitude_phrases=["thanks", "thank you"],
)

agent = VoiceAgent(
    system_instruction="You are a practical cooking assistant.",
    topic_guard=topic_guard,
    farewell_detector=farewell_detector,
)
agent.run()
```

---

## 09. Full-Featured Production Agent

See [`examples/09_full_agent.py`](https://github.com/merhasmukh/edgevoiceai/blob/main/examples/09_full_agent.py) for a complete customer support agent combining `RAGRetriever`, `@tool` functions, `SQLiteMemoryStore`, `TopicGuard`, `FarewellDetector`, and `WhatsAppConfig`.

---

## 10. Logging & Trace File (`edgevoice_logs.log`)

Enable full structured tracing (VAD, Gemini Live turns, tool calls, RAG, WhatsApp) to a rotating 5 MB log file using `enable_logging()`, `VoiceAgent(..., log_file=...)`, or `EDGEVOICEAI_LOG_FILE`:

```python
from edgevoiceai import VoiceAgent, enable_logging

enable_logging(level="DEBUG", log_file="edgevoice_logs.log")

agent = VoiceAgent(
    system_instruction="You are a helpful voice assistant.",
    log_file="edgevoice_logs.log",
)
agent.run()
```
