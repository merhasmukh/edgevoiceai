"""
Example 03 — Conversation Memory
==================================
Enable memory so the agent remembers what was said across turns.
Two backends are shown: in-memory (default) and SQLite (persistent).

Requirements:
    pip install edgevoiceai
    export GEMINI_API_KEY="your-key-here"

Run:
    python examples/03_memory.py
"""

from edgevoiceai import VoiceAgent, tool

# ── Option A: in-memory (resets every run) ───────────────────────────────────
# agent = VoiceAgent(
#     system_instruction="You are a helpful assistant with a good memory.",
#     memory=True,          # shorthand for InMemoryMemoryStore()
# )

# ── Option B: SQLite (survives restarts) ─────────────────────────────────────
from edgevoiceai import SQLiteMemoryStore

memory = SQLiteMemoryStore(db_path="conversation_history.db")


@tool
def remember_note(note: str) -> str:
    """Saves an important note the user wants to remember later.

    Args:
        note: The text the user wants to store.
    """
    # In production you'd persist this somewhere; here we just echo back.
    return f"Got it! I've noted: '{note}'"


agent = VoiceAgent(
    system_instruction=(
        "You are a personal assistant with persistent memory. "
        "Reference past conversations naturally when relevant."
    ),
    tools=[remember_note],
    memory=memory,
)

agent.run()
