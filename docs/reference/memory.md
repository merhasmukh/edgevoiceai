# Memory & Session Reference

This section documents conversation session tracking, message models, in-memory storage (`InMemoryMemoryStore`), and persistent SQLite storage (`SQLiteMemoryStore`).

---

## Quick Usage Examples

### Shorthand & Persistent Storage in `VoiceAgent`

Pass `memory=True` for automatic ephemeral session history, or pass a `SQLiteMemoryStore` instance to persist dialogue and user profile facts across restarts:

```python
from edgevoiceai import SQLiteMemoryStore, VoiceAgent

# Option 1: quick in-memory tracking
ephemeral_agent = VoiceAgent(
    system_instruction="You are a helpful assistant.",
    memory=True,
)

# Option 2: persistent SQLite database
persistent_agent = VoiceAgent(
    system_instruction="You are a helpful assistant.",
    memory=SQLiteMemoryStore(db_path="conversations.db"),
)
```

### Seeding Profiles & Reading Context Prompts

Pre-populate known user attributes (name, city, plan) so `VoiceAgent` injects them into the system prompt automatically:

```python
from edgevoiceai import InMemoryMemoryStore

memory = InMemoryMemoryStore()
await memory.update_profile("user_42", {"name": "Asha", "preferred_language": "English"})
await memory.add_message("user_42", role="user", content="Hi there!")

# Rendered automatically by VoiceAgent before connecting to Gemini Live
prompt_block = await memory.build_context_prompt("user_42")
```

---

## ChatMessage & ConversationSession

::: edgevoiceai.memory.message
    options:
      show_root_heading: true
      members:
        - ChatMessage
        - ConversationSession

---

## Memory Stores

### BaseMemoryStore

::: edgevoiceai.memory.stores.base
    options:
      show_root_heading: true
      members:
        - BaseMemoryStore

### InMemoryMemoryStore

::: edgevoiceai.memory.stores.memory
    options:
      show_root_heading: true
      members:
        - InMemoryMemoryStore

### SQLiteMemoryStore

::: edgevoiceai.memory.stores.sqlite
    options:
      show_root_heading: true
      members:
        - SQLiteMemoryStore
