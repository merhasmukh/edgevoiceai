# EdgeVoiceAI — Examples

Progressively complex examples showing the full range of the framework.

## Setup

```bash
pip install edgevoiceai
export GEMINI_API_KEY="your-key-here"
```

---

## Examples

| File | What it shows |
|------|---------------|
| [`01_hello_voice.py`](01_hello_voice.py) | Minimal agent — 5 lines |
| [`02_tools.py`](02_tools.py) | `@tool` decorator — auto-infer schema from type hints |
| [`03_memory.py`](03_memory.py) | Conversation memory — in-memory and SQLite |
| [`04_rag_knowledge_base.py`](04_rag_knowledge_base.py) | RAG — index plain text, semantic search during conversation |
| [`05_sensor_iot.py`](05_sensor_iot.py) | IoT sensors — read hardware telemetry, explain readings |
| [`06_whatsapp_notifications.py`](06_whatsapp_notifications.py) | WhatsApp — two-turn confirmation gate |
| [`07_inline_tools.py`](07_inline_tools.py) | `@agent.tool()` — register tools with shared app state |
| [`08_guardrails.py`](08_guardrails.py) | Topic guard + farewell detection |
| [`09_full_agent.py`](09_full_agent.py) | Everything combined — production-ready customer support agent |
| [`10_logging.py`](10_logging.py) | Rotating file (`edgevoice_logs.log`) & structured console tracing |

---

## Quick comparison with LangChain-style simplicity

```python
# ── define a tool ────────────────────────────────────────────────────────────
from edgevoiceai import VoiceAgent, tool

@tool
async def get_weather(city: str) -> str:
    """Gets current weather for a city."""
    return f"Sunny in {city}, 28°C"   # replace with real API call

# ── create and run the agent ─────────────────────────────────────────────────
agent = VoiceAgent(
    system_instruction="You are a helpful weather assistant.",
    tools=[get_weather],
)

agent.run()   # blocking — press Ctrl+C to stop
```

That's it. No config objects required. No manual schema writing. No `asyncio.run()` boilerplate.

---

## Common patterns

### Add memory in one line
```python
agent = VoiceAgent(..., memory=True)          # in-memory
agent = VoiceAgent(..., memory=SQLiteMemoryStore("history.db"))  # persistent
```

### Register tools on the fly
```python
agent = VoiceAgent(...)

@agent.tool()
def my_tool(x: str) -> str:
    """Does something useful."""
    return x.upper()
```

### RAG in a few lines
```python
retriever = RAGRetriever(GeminiEmbeddings(), InMemoryVectorStore())
await retriever.add_texts(["Fact 1", "Fact 2"], titles=["Title 1", "Title 2"])
```

### Trace everything to a rotating log file
```python
agent = VoiceAgent(..., log_file="edgevoice_logs.log")
# Or via env var: export EDGEVOICEAI_LOG_FILE="edgevoice_logs.log"
```
