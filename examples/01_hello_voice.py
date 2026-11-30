"""
Example 01 — Hello Voice Agent
================================
The absolute minimum to run a voice agent.

Requirements:
    pip install edgevoiceai
    export GEMINI_API_KEY="your-key-here"

Run:
    python examples/01_hello_voice.py
"""

from edgevoiceai import VoiceAgent

agent = VoiceAgent(
    system_instruction="You are a helpful, friendly voice assistant. Keep answers short.",
)

# Runs until the user says goodbye (or presses Ctrl+C)
agent.run()
