# Memory & Context Profiles

Full-duplex voice agents often interact with users across multiple turns or multiple days. Remembering user facts (name, location, preferences, tier) makes the assistant feel intelligent and personal.

`edgevoiceai` separates memory into:
1. **Dialogue History** — raw chronological turns (`ChatMessage` models).
2. **Entity & Profile State** — key-value facts extracted during conversations.
3. **Dynamic Prompt Injection** — automatically formatted context into the system prompt every session.

---

## 1. Memory store implementations

| Class | Persistence | Use case |
|---|---|---|
| `InMemoryMemoryStore` | In-process RAM | Testing, single-session demos |
| `SQLiteMemoryStore` | File-backed SQLite | Production edge devices, persistent multi-session |

---

## 2. `memory=True` shorthand

The simplest way to enable memory — `VoiceAgent` creates an `InMemoryMemoryStore` automatically:

```python
from edgevoiceai import VoiceAgent

agent = VoiceAgent(
    system_instruction="You are a helpful assistant with a good memory.",
    memory=True,
)
agent.run()
```

---

## 3. Persistent memory with `SQLiteMemoryStore`

```python
from edgevoiceai import VoiceAgent, SQLiteMemoryStore

agent = VoiceAgent(
    system_instruction="You are a personal assistant.",
    memory=SQLiteMemoryStore(db_path="conversations.db"),
)
agent.run()
```

The database automatically initializes `voice_sessions`, `voice_messages`, and `voice_profiles` tables on first use.

---

## 4. Pre-seeding user profiles

```python
import asyncio
from edgevoiceai import InMemoryMemoryStore

async def example():
    memory = InMemoryMemoryStore()
    session_id = "user_42"

    # Pre-seed known profile details
    await memory.update_profile(session_id, {
        "user_name": "Rohan Sharma",
        "city": "Mumbai",
        "tier": "Premium Gold",
    })

    # Add dialogue turns manually
    await memory.add_message(session_id, role="user", content="Hello!")
    await memory.add_message(session_id, role="assistant", content="Hello Rohan! How can I help?")

    # Inspect the generated context prompt
    context_prompt = await memory.build_context_prompt(session_id)
    print(context_prompt)

asyncio.run(example())
```

Output:
```text
[KNOWN USER CONTEXT]
• User Name: Rohan Sharma
• City: Mumbai
• Tier: Premium Gold
(Use these known details naturally; do not repeatedly re-ask the user for them)
```

---

## 5. Automatic context injection in `VoiceAgent`

When a memory store is set, `VoiceAgent` automatically:
1. Records every AI turn via `memory.add_message(session_id, role="assistant", content=...)`.
2. Calls `memory.build_context_prompt(session_id)` before each Gemini handshake.
3. Injects the resulting profile block into the effective system instruction.

```python
from edgevoiceai import VoiceAgent, SQLiteMemoryStore

agent = VoiceAgent(
    system_instruction="You are a personal banking assistant.",
    memory=SQLiteMemoryStore("banking.db"),
)

# Inspect effective prompt at any time
prompt = await agent.build_effective_system_instruction("session_xyz")
print(prompt)
```

---

## 6. Passing a memory store object directly

You can still pass a fully-configured store as before — both APIs are supported:

```python
from edgevoiceai import VoiceAgent, VoiceConfig, InMemoryMemoryStore

memory = InMemoryMemoryStore()
await memory.update_profile("user_1", {"name": "Priya", "language": "Hindi"})

agent = VoiceAgent(
    config=VoiceConfig(api_key="..."),
    memory=memory,                # pass the instance directly
)
```

| `memory=` value | Behaviour |
|---|---|
| `True` | Creates `InMemoryMemoryStore()` automatically |
| `False` or `None` | No memory — stateless sessions |
| `BaseMemoryStore` instance | Uses your store as-is |
