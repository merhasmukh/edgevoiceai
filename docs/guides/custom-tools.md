# Custom Tools & Prompt Templates

Tools give a Voice AI assistant real-world agency — querying databases, scheduling appointments, triggering notifications, or reading hardware sensors.

`edgevoiceai` offers **two ways** to define tools, from zero-boilerplate to full control.

---

## 1. The `@tool` Decorator (Recommended)

The fastest way to create a tool. Decorate any sync or async function — the framework auto-infers `name`, `description`, and the full Gemini JSON schema from your type hints and docstring:

```python
from edgevoiceai import tool, VoiceAgent

@tool
async def check_order_status(order_id: str) -> str:
    """Looks up the current status of a customer order.

    Args:
        order_id: The order ID provided at checkout (e.g. 'ORD-12345').
    """
    statuses = {"ORD-001": "Shipped", "ORD-002": "Delivered"}
    return statuses.get(order_id.upper(), "Order not found.")

agent = VoiceAgent(
    system_instruction="You are a customer support assistant.",
    tools=[check_order_status],
)
agent.run()
```

### Schema auto-inference rules

| Python type | Gemini schema type |
|---|---|
| `str` | `STRING` |
| `int` | `INTEGER` |
| `float` | `NUMBER` |
| `bool` | `BOOLEAN` |
| `list[T]` | `ARRAY` with item schema |
| `dict` | `OBJECT` |
| `Optional[T]` | type of `T`, not in `required` |
| `Literal["a","b"]` | `STRING` with `enum` |
| `Annotated[str, "desc"]` | `STRING` with `description` |

### `@tool` with options

```python
@tool(prompt_instruction="Always confirm the date before booking.")
async def book_slot(date: str, time: str) -> str:
    """Books a time slot on a given date."""
    return f"Booked {date} at {time}."
```

### Calling decorated functions normally

`FunctionTool.__call__` delegates to the original function, so tests work without mocking:

```python
result = check_order_status("ORD-001")  # Returns "Shipped" directly
```

---

## 2. `agent.tool()` — Inline Registration with App State

Register tools directly on the agent instance. Useful when tools need access to your application's state or closures:

```python
from edgevoiceai import VoiceAgent

cart: list[str] = []
agent = VoiceAgent(system_instruction="You are a shopping assistant.")

@agent.tool()
def add_to_cart(item: str, quantity: int = 1) -> str:
    """Adds an item to the shopping cart."""
    for _ in range(quantity):
        cart.append(item)
    return f"Added {quantity}× {item}. Cart has {len(cart)} items."

@agent.tool()
def view_cart() -> str:
    """Shows all items currently in the cart."""
    return ", ".join(cart) if cart else "Cart is empty."

agent.run()
```

---

## 3. `BaseTool` — Full Control

Subclass `BaseTool` when you need an explicit schema, custom `prompt_instruction`, or complex execution logic:

```python
from typing import Any, Dict, Optional
from edgevoiceai import BaseTool, ToolExecutionContext, ToolResult

class WarehouseSensorTool(BaseTool):
    """Monitors live warehouse temperature and humidity."""

    @property
    def name(self) -> str:
        return "read_warehouse_sensors"

    @property
    def description(self) -> str:
        return "Reads current temperature and humidity from warehouse sensors."

    @property
    def parameters_schema(self) -> Dict[str, Any]:
        return {
            "type": "OBJECT",
            "properties": {
                "zone": {
                    "type": "STRING",
                    "description": "Warehouse zone (e.g. 'cold_storage', 'loading_dock').",
                }
            },
            "required": ["zone"],
        }

    @property
    def prompt_instruction(self) -> Optional[str]:
        return (
            "• WAREHOUSE SENSOR RULE (`read_warehouse_sensors`):\n"
            "  1. Call when asked about temperature or warehouse conditions.\n"
            "  2. Report both readings in a conversational tone.\n"
            "  3. Do not invent readings."
        )

    async def execute(self, args: Dict[str, Any], context: ToolExecutionContext) -> ToolResult:
        zone = args.get("zone", "main_floor")
        temp_c = 4.2 if zone == "cold_storage" else 22.5
        humidity = 85.0 if zone == "cold_storage" else 45.0

        return ToolResult(
            status="success",
            message=f"Zone '{zone}': {temp_c}°C, {humidity}% humidity.",
            data={"zone": zone, "temp_c": temp_c, "humidity": humidity},
            jit_instruction=(
                f"State the {zone} conditions clearly in 1 spoken sentence. "
                "Flag if temperature is outside the safe range."
            ),
        )
```

---

## 4. Dynamic Prompt Composition

### The problem with monolithic prompts
Traditional voice agents hardcode tool usage rules into one giant system prompt. When tools change, the prompt drifts.

### The solution: Self-describing tools
Each tool declares its own `prompt_instruction`. When registered, `ToolRegistry.build_tools_instruction()` aggregates them:

```text
[ACTIVE TOOLS & USAGE RULES]
• APPOINTMENT BOOKING PROTOCOL (`book_appointment`):
  1. Only invoke when the user explicitly requests to book.
  2. Ask for day and service before booking.
  3. Confirm in 1 concise spoken sentence.

• KNOWLEDGE RETRIEVAL RULE (`search_knowledge`):
  1. Call when asked factual or domain questions.
  2. Base your response strictly on retrieved knowledge in 1-2 sentences.
```

`VoiceAgent` automatically injects this alongside the base persona prompt during the Gemini Live handshake.

---

## 5. The 2-Turn Confirmation Pattern

Outbound actions (sending messages, booking, payments) should never trigger on the first turn.

```mermaid
sequenceDiagram
    autonumber
    actor User as User (Voice)
    participant Agent as VoiceAgent (AI)
    participant Tool as TwoTurnConfirmationTool

    User->>Agent: "Send the summary to 9876543210 on WhatsApp"
    Note over Agent: Turn 1 — Gate Closed
    Agent->>User: "Your phone number is 9876543210, correct?"
    User->>Agent: "Yes, that's right."
    Note over Agent: Turn 2 — Gate Verified
    Agent->>Tool: execute(phone="9876543210", message="...")
    Tool-->>Agent: ToolResult(status="sent")
    Agent->>User: "Sent to your WhatsApp!"
```

Build your own with `TwoTurnConfirmationNotificationTool`:

```python
from edgevoiceai import TwoTurnConfirmationNotificationTool

async def send_sms(target: str, content: str) -> dict:
    await sms_api.send(to=target, body=content)
    return {"status": "sent"}

sms_tool = TwoTurnConfirmationNotificationTool(
    name="send_sms",
    description="Sends an SMS after explicit 2-turn confirmation.",
    parameters_schema={
        "type": "OBJECT",
        "properties": {
            "phone_number": {"type": "STRING", "description": "Recipient phone number."},
            "message_text": {"type": "STRING", "description": "SMS body text."},
        },
        "required": ["phone_number", "message_text"],
    },
    sender_func=send_sms,
    phone_param="phone_number",
    text_param="message_text",
)
```

---

## 6. Understanding `ToolResult`

```python
@dataclass
class ToolResult:
    status: str = "success"              # "success", "error", "confirmation_required", etc.
    message: Optional[str] = None        # Text feedback for Gemini's next turn
    data: Dict[str, Any] = ...           # Structured data payload
    jit_instruction: Optional[str] = None  # Dynamic guidance injected only for this turn
    client_event: Optional[Dict] = None  # Event pushed to UI clients
    queued_audio_url: Optional[str] = None  # Audio file to play after AI speech
```

### Just-In-Time (JIT) instructions

A JIT instruction gives dynamic, context-specific guidance to Gemini for **that turn only** — without cluttering the global system prompt:

```python
return ToolResult(
    status="success",
    message="Motor temperature is 42°C.",
    jit_instruction=(
        "Warn the user that the motor temperature is critical. "
        "Recommend shutting it down in 1 spoken sentence."
    ),
)
```

---

## 7. `ToolRegistry` — Mixing `@tool` and `BaseTool`

`ToolRegistry` accepts plain functions, `FunctionTool` instances, and `BaseTool` subclasses interchangeably:

```python
from edgevoiceai import ToolRegistry

registry = ToolRegistry([
    check_order_status,       # plain @tool function
    get_product_info,         # another @tool
    WarehouseSensorTool(),    # BaseTool subclass
])

agent = VoiceAgent(tools=registry)
```

Or register one-by-one:

```python
registry = ToolRegistry()
registry.register(check_order_status)
registry.register(WarehouseSensorTool())
```
