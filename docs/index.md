# Voice AI Framework

<p align="center">
  <strong>A modular, full-duplex conversational voice framework for Python 3.10+</strong><br>
  <em>Built for edge devices (Raspberry Pi, Linux) and laptops (macOS, Windows) powered by Google Gemini Live.</em>
</p>

---

## 🌟 Overview

The **Voice AI Framework** is a developer-first library for building low-latency, full-duplex conversational voice assistants. It bridges physical hardware microphones and speakers with Google Gemini's real-time bidirectional streaming API (`bidiGenerateContent`), enabling natural spoken conversations with instant turn-taking and barge-in interruptions.

Unlike traditional voice wrappers that rely on sequential STT → LLM → TTS pipelines, this framework operates over a continuous, bidirectional audio WebSocket connection.

---

## ⚡ Quick taste

```python
from edgevoiceai import VoiceAgent, tool

@tool
async def get_weather(city: str) -> str:
    """Gets current weather for a city."""
    return f"Sunny in {city}, 28°C"

agent = VoiceAgent(
    system_instruction="You are a helpful weather assistant.",
    tools=[get_weather],
    memory=True,
)

agent.run()   # blocking — press Ctrl+C to stop
```

No config objects required. No manual schema writing. No `asyncio.run()` boilerplate.

---

## 🏗️ Architecture

```mermaid
flowchart LR
    subgraph Client ["Client Device (Mac / Windows / Linux / Raspberry Pi)"]
        direction TB
        Mic["🎙️ MicrophoneStream\n(16kHz Native Mono PCM)"] --> VAD["⚡ VoiceActivityDetector\n(Energy Gating & Syllable Onset)"]
        VAD --> ClientWS["WebSockets Client\n(realtimeInput)"]
        
        ServerWS["WebSockets Receiver\n(serverContent)"] --> Player["🔊 AudioPlayer\n(24kHz Non-blocking PCM)"]
        ServerWS --> Dispatcher["🔧 Tool Dispatcher\n(ToolRegistry)"]
        
        Memory["🧠 MemoryStore\n(Profile & Entities)"] <--> Dispatcher
    end

    subgraph Cloud ["Google Gemini Live Service"]
        GeminiLive["Gemini Live WebSocket\n(gemini-3.1-flash-live-preview)"]
    end

    ClientWS -->|Low-Latency PCM| GeminiLive
    GeminiLive -->|Streaming Audio & Tool Calls| ServerWS
```

---

## ✨ Key Capabilities

### ⚡ Ultra-Low Latency & Natural Barge-In
- **Continuous 16kHz Streaming**: Direct native hardware capture eliminates software resampling lag.
- **Natural Barge-In**: When you speak while the assistant is speaking, the speaker buffer clears instantly (<50ms).
- **Acoustic Echo Resistance**: Calibrated energy thresholds and streak detection prevent laptop speakers from interrupting themselves.

### 🧩 Simple Tool Definition
- **`@tool` decorator**: Convert any Python function into a Gemini-ready tool — name, description, and JSON schema are auto-inferred from type hints and docstrings.
- **`BaseTool` subclassing**: Full control over schema, verbal etiquette, and JIT instructions for power users.
- **`agent.tool()` instance decorator**: Register tools inline with access to your app's state.

### 🔍 Plug-and-Play RAG
- **`add_texts()`**: One-call document indexing on `RAGRetriever`.
- **`KnowledgeBaseTool.from_texts()`**: Build a fully-indexed RAG tool from plain text in one `await` call.
- **`retriever.as_tool()`**: Wrap any retriever as a `KnowledgeBaseTool` with zero boilerplate.
- **Storage Backends**: `InMemoryVectorStore`, `QdrantVectorStore`, `PineconeVectorStore`.

### 🧠 Conversation Memory
- `memory=True` → automatic `InMemoryMemoryStore`.
- `memory=SQLiteMemoryStore("path.db")` → persistent across restarts.
- Entity extraction, profile injection, and dialogue history built-in.

### 📱 Safe WhatsApp Notifications
- **Two-Turn Gate**: Requires explicit verbal phone number confirmation before dispatching.
- **Multi-Gateway**: Compatible with Meta Cloud API and custom webhook endpoints.
- **Format-agnostic phone normalization**: Works with any country prefix, not just India.

### 🎙️ Multi-Platform Audio Device Routing
- Automatically detects and routes across USB sound cards, I2S DACs, or built-in laptop hardware.
- Cross-platform: macOS (CoreAudio), Windows (WASAPI/MME), Linux (ALSA/PulseAudio), Raspberry Pi.

### 📋 Structured Logging
- All runtime events use `logging.getLogger("edgevoiceai.*")` — integrate with your existing log pipeline.
- Configure verbosity with standard Python `logging.basicConfig(level=logging.DEBUG)`.

---

## 🚀 Getting Started

Ready to build your first voice assistant in 5 minutes?

👉 **[Go to the 5-Minute Quickstart Guide](quickstart.md)**
