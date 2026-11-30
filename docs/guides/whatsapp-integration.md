# WhatsApp Notifications & Messaging

`edgevoiceai` provides an integrated WhatsApp messaging pipeline with:
- **Multi-Provider Support**: Official **Meta Cloud API** (direct text & approved templates) or any custom webhook/gateway URL.
- **Format-agnostic phone normalization**: Strips country prefix, leading zeros, and dummy numbers. The India-specific starting-digit guard (`6–9`) only applies when `phone_prefix="91"`.
- **Strict 2-Turn Confirmation Protocol**: Explicit verbal phone number confirmation before any dispatch.
- **Zero-Boilerplate Hook**: Pass `whatsapp=WhatsAppConfig(...)` to `VoiceAgent` — the tool is auto-registered.

---

## 1. Configuration

### Option A — Meta WhatsApp Business Cloud API

```bash
export WHATSAPP_TOKEN="EAAG..."                 # Meta Permanent System User Token
export WHATSAPP_PHONE_NUMBER_ID="10492837482"   # Meta Registered Sender Phone Number ID
export WHATSAPP_DEFAULT_TEMPLATE=""             # Leave empty for direct text
export WHATSAPP_DEFAULT_LANGUAGE="en"           # Template language (e.g. "en", "hi")
export WHATSAPP_PHONE_PREFIX="91"               # Country code (e.g. 91 India, 1 US, 44 UK)
```

### Option B — Custom Gateway / Webhook Relay

```bash
export WHATSAPP_SERVICE_URL="https://api.yourcompany.com/v1/whatsapp/send"
export WHATSAPP_API_KEY="your-gateway-secret"
```

Payload sent to your endpoint:
```json
{
  "phone": "919876543210",
  "message": "Here is your report...",
  "template": "",
  "language": "en"
}
```

---

## 2. Auto-registration (recommended)

Pass `whatsapp=WhatsAppConfig(...)` directly into `VoiceAgent` — the `WhatsAppNotificationTool` is created and registered automatically:

```python
import os
from edgevoiceai import VoiceAgent, WhatsAppConfig

agent = VoiceAgent(
    system_instruction="You are a helpful assistant.",
    whatsapp=WhatsAppConfig.from_env(),   # reads all WHATSAPP_* env vars
)
agent.run()
```

Or inline:

```python
from edgevoiceai import VoiceAgent, WhatsAppConfig

agent = VoiceAgent(
    system_instruction="You are a helpful assistant.",
    whatsapp=WhatsAppConfig(
        token=os.environ["WHATSAPP_TOKEN"],
        phone_number_id=os.environ["WHATSAPP_PHONE_NUMBER_ID"],
        phone_prefix="1",    # US numbers — digit guard is format-agnostic
    ),
)
agent.run()
```

> [!NOTE]
> When `phone_prefix` is not `"91"`, the India-specific starting-digit restriction is not applied. Any valid non-dummy phone number is accepted.

---

## 3. The strict 2-turn confirmation protocol

Outbound messaging must never trigger on the first turn.

```mermaid
sequenceDiagram
    autonumber
    actor User as User (Voice)
    participant Agent as VoiceAgent (AI)
    participant Tool as WhatsAppNotificationTool
    participant Meta as Meta Cloud API

    User->>Agent: "Send this recipe to 9876543210 on WhatsApp"
    Note over Tool: Turn 1 — Gate Closed
    Agent->>User: "Your phone number is 9876543210, correct?"
    User->>Agent: "Yes, that's right."
    Note over Tool: Turn 2 — Gate Verified
    Agent->>Tool: execute(phone="9876543210", message="Recipe...")
    Tool->>Meta: POST /v21.0/{phone_number_id}/messages
    Meta-->>Tool: 200 OK
    Tool-->>Agent: ToolResult(status="success")
    Agent->>User: "I've sent the recipe to your WhatsApp!"
```

If the model attempts to skip confirmation, the tool returns:

```json
{
  "status": "confirmation_required",
  "message": "Phone number recorded, but message is held. Please say: 'Your number is 9876543210, correct?' and wait for confirmation before calling again."
}
```

---

## 4. Manual tool instantiation (for customization)

```python
from edgevoiceai import VoiceAgent, WhatsAppConfig, WhatsAppNotificationTool

wa_config = WhatsAppConfig(
    token=os.environ.get("WHATSAPP_TOKEN", ""),
    phone_number_id=os.environ.get("WHATSAPP_PHONE_NUMBER_ID", ""),
    phone_prefix="44",   # UK — no India-specific digit guard
    timeout=15.0,
)

wa_tool = WhatsAppNotificationTool(config=wa_config)

agent = VoiceAgent(
    system_instruction="You are a UK customer support assistant.",
    tools=[wa_tool],
)
agent.run()
```

---

## 5. Phone normalization behaviour

The `WhatsAppClient.normalize_phone()` method:

1. Strips all non-digit characters.
2. If the number already starts with the country prefix (e.g. `919876543210` with prefix `91`) → strips the prefix to get the local number.
3. Strips a leading `0` on 11-digit numbers (e.g. `09876543210` → `9876543210`).
4. Rejects if the remaining length ≠ 10 digits.
5. Rejects trivially sequential or repeated-digit numbers.
6. **India only** (`phone_prefix="91"`): rejects numbers not starting with `6–9`.
7. Prepends the prefix before returning (e.g. `919876543210`).

For US numbers (`prefix="1"`) the starting-digit restriction is not applied.
