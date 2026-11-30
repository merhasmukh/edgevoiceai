# EdgeVoiceAI

<p align="center">
  <strong>A modular, full-duplex conversational voice AI framework for Python 3.10+</strong><br>
  <em>Built for edge devices (Raspberry Pi, Linux) and laptops (macOS, Windows) powered by Google Gemini Live.</em>
</p>

<p align="center">
  <a href="https://pypi.org/project/edgevoiceai/"><img src="https://img.shields.io/pypi/v/edgevoiceai.svg" alt="PyPI version"></a>
  <a href="https://pypi.org/project/edgevoiceai/"><img src="https://img.shields.io/pypi/pyversions/edgevoiceai.svg" alt="Python Versions"></a>
  <a href="https://github.com/merhasmukh/edgevoiceai/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT"></a>
  <a href="https://merhasmukh.github.io/edgevoiceai/"><img src="https://img.shields.io/badge/docs-MkDocs-teal.svg" alt="Documentation"></a>
</p>

---

## 🌟 Overview

**EdgeVoiceAI** is a developer-first Python library for building low-latency, full-duplex conversational voice assistants. It connects physical hardware microphones and speakers directly with Google Gemini's real-time bidirectional streaming API (`bidiGenerateContent`), enabling natural spoken interactions with instant turn-taking and barge-in interruptions.

Unlike traditional voice wrappers that chain disjointed Speech-To-Text (STT) $\rightarrow$ LLM $\rightarrow$ Text-To-Speech (TTS) pipelines with noticeable latency, EdgeVoiceAI operates over a single, continuous, bidirectional audio WebSocket connection.

---

## 🏗️ Architecture

<p align="center">
  <img src="https://raw.githubusercontent.com/merhasmukh/edgevoiceai/main/docs/assets/architecture.svg" alt="EdgeVoiceAI Architecture" width="100%">
</p>

```text
+-----------------------------------------------------------------------+
|        Client Device (macOS / Linux / Windows / Raspberry Pi)         |
|                                                                       |
|   [🎙️ MicrophoneStream (16kHz Native Mono PCM)]                       |
|                │                                                      |
|                ▼                                                      |
|   [⚡ VoiceActivityDetector (Energy Gating & Syllable Onset)]          |
|                │                                                      |
|                ▼                                                      |
|   [📤 WebSockets Client (realtimeInput audio frames)]                 |
|                │                                      ▲               |
+────────────────┼──────────────────────────────────────┼───────────────+
                 │                                      │
                 │ 16kHz PCM Stream                     │
                 ▼                                      │
+───────────────────────────────────────────────────────┼───────────────+
|                  Google Gemini Live Service           │               |
|                (gemini-3.1-flash-live-preview)        │               |
+───────────────────────────────────────────────────────┼───────────────+
                 │                                      │
                 │ 24kHz Streaming Audio & Tool Calls   │
                 ▼                                      │
+────────────────┼──────────────────────────────────────┼───────────────+
|                ▼                                                      |
|   [📥 WebSockets Receiver (serverContent)]                            |
|          │                                                            |
|          ├─────────────────────────────┐                              |
|          ▼                             ▼                              |
|   [🔊 AudioPlayer (24kHz PCM)]   [🔧 Tool Dispatcher (ToolRegistry)]  |
|    • <50ms Instant Barge-In Cancel             │                      |
|    • Acoustic Echo Suppression                 ▼                      |
|                                  [🧠 Memory & Vector Stores]          |
|                                     (SQLite / Qdrant / Pinecone)      |
+-----------------------------------------------------------------------+
```

---

## ✨ Key Features

- **⚡ Ultra-Low Latency & Instant Barge-In**: Real-time 16kHz continuous streaming. When you speak while the assistant responds, playback clears instantly (<50ms) to yield the floor naturally.
- **🧩 `@tool` Decorator & Self-Describing Tools**: Turn any sync/async Python function into a tool with `@tool` (auto-infers name, description, and Gemini JSON schema from type hints & docstrings), or subclass `BaseTool` for full control.
- **🎙️ Cross-Platform Audio Engine**: Powered by PortAudio (`edgevoiceai[audio]`) with automatic hardware enumeration across macOS (CoreAudio), Linux / Raspberry Pi (ALSA/PulseAudio), and Windows (WASAPI/MME).
- **🔍 Plug-and-Play RAG Integration**: One-line `KnowledgeBaseTool.from_texts(...)`, `RAGRetriever.add_texts(...)`, and `retriever.as_tool(...)` backed by `InMemoryVectorStore`, `QdrantVectorStore`, or `PineconeVectorStore`.
- **🧠 Simple Memory**: `memory=True` for instant `InMemoryMemoryStore`, or `SQLiteMemoryStore("history.db")` for persistence across restarts.
- **🛡️ Conversational Guardrails**: Turn-aware farewell detectors, topic safety guards, and entity memory management.
- **📲 Built-in Notification Tools**: Two-turn confirmation WhatsApp dispatch tool with format-agnostic phone number normalization.

---

## 📦 Installation

### 1. Install System Audio Dependencies (PortAudio)

EdgeVoiceAI uses PortAudio for native, cross-platform audio streaming (`pyaudio` is optional and installed via the `[audio]` extra).

- **macOS**:
  ```bash
  brew install portaudio
  ```
- **Linux / Raspberry Pi**:
  ```bash
  sudo apt-get update
  sudo apt-get install -y portaudio19-dev libasound2-dev python3-pyaudio
  ```
- **Windows**:
  Pre-compiled wheels are included automatically via `edgevoiceai[audio]`.

### 2. Install EdgeVoiceAI via pip

```bash
# Core package (no PyAudio required — great for headless/server/RAG testing)
pip install edgevoiceai

# With live microphone & speaker audio support
pip install "edgevoiceai[audio]"

# With specific optional extras
pip install "edgevoiceai[qdrant]"    # Qdrant vector store support
pip install "edgevoiceai[pinecone]"  # Pinecone vector store support
pip install "edgevoiceai[media]"     # Pygame audio sound effects

# Or install all extras
pip install "edgevoiceai[all]"
```

---

## 🚀 5-Minute Quickstart

### 1. Set Your Gemini API Key

```bash
export GEMINI_API_KEY="your-google-ai-studio-api-key"
# Or add GEMINI_API_KEY=... to a local .env file (auto-loaded)
```

### 2. Run a Full-Duplex Voice Assistant

```python
from edgevoiceai import VoiceAgent, tool


@tool(prompt_instruction="Always verbally confirm the date and time before booking.")
async def book_appointment(name: str, date: str, time: str) -> str:
    """Schedules a consultation appointment for the user.

    Args:
        name: Customer name.
        date: Date of appointment (YYYY-MM-DD).
        time: Time (e.g. '10:00 AM').
    """
    return f"Appointment booked for {name} on {date} at {time}."


agent = VoiceAgent(
    system_instruction=(
        "You are a friendly, concise voice assistant. "
        "Keep responses natural, conversational, and direct."
    ),
    voice="Puck",         # Puck, Charon, Aoede, Fenrir, Kore
    tools=[book_appointment],
    memory=True,          # Auto-creates InMemoryMemoryStore
)

# Blocking synchronous runner — press Ctrl+C to stop
agent.run()
```

> Want more examples (RAG, IoT sensors, SQLite memory, WhatsApp notifications, guardrails, logging)? Check out the [`examples/`](examples/) folder!

### 3. Tracing & Debugging (`edgevoice_logs.log`)

`edgevoiceai` is quiet by default (`NullHandler`). To write full `DEBUG` traces (VAD, turns, tool calls, RAG, and connection events) to a rotating log file:

```python
from edgevoiceai import VoiceAgent

agent = VoiceAgent(
    system_instruction="You are a helpful assistant.",
    log_file="edgevoice_logs.log",  # or export EDGEVOICEAI_LOG_FILE=edgevoice_logs.log
)
```

---

## 📖 Documentation

Comprehensive documentation, tutorials, architecture deep-dives, and API references are available at:
**[https://merhasmukh.github.io/edgevoiceai/](https://merhasmukh.github.io/edgevoiceai/)**

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).
