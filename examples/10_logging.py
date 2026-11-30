"""
Example 10 — Logging & Full Trace File (edgevoice_logs.log)
============================================================
By default edgevoiceai uses a NullHandler so importing it never clutters
your terminal or creates files.  Enable rotating file + console logging in
one line whenever you want to trace VAD, WebSocket turns, RAG, or tools.

Three ways to enable logging:
    1. enable_logging(level="DEBUG", log_file="edgevoice_logs.log")
    2. VoiceAgent(..., log_file="edgevoice_logs.log")
    3. export EDGEVOICEAI_LOG_FILE="edgevoice_logs.log"

Requirements:
    pip install "edgevoiceai[audio]"
    export GEMINI_API_KEY="your-key-here"

Run:
    python examples/10_logging.py
"""

from edgevoiceai import VoiceAgent, enable_logging, tool

# Option 1: explicit global helper (5 MB rotating file, keeps 3 backups)
enable_logging(level="DEBUG", log_file="edgevoice_logs.log")


@tool
def ping() -> str:
    """Simple health check tool."""
    return "pong"


# Option 2: pass log_file= / log_level= directly on VoiceAgent
agent = VoiceAgent(
    system_instruction="You are a concise voice assistant.",
    tools=[ping],
    log_file="edgevoice_logs.log",
    log_level="DEBUG",
)

agent.run()
