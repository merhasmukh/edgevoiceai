# WhatsApp Reference

This section documents the WhatsApp notification subsystem (`WhatsAppConfig`, `WhatsAppClient`, `WhatsAppNotificationTool`) and its underlying two-turn verbal confirmation pattern (`TwoTurnConfirmationNotificationTool`).

---

## Quick Usage Examples

### Zero-Boilerplate Setup on `VoiceAgent`

Passing `whatsapp=WhatsAppConfig(...)` automatically registers `WhatsAppNotificationTool` along with its verbal confirmation rules—no manual tool registration needed:

```python
import os
from edgevoiceai import VoiceAgent, WhatsAppConfig

agent = VoiceAgent(
    system_instruction="Help users send summaries on WhatsApp after confirming their number.",
    whatsapp=WhatsAppConfig(
        token=os.environ.get("WHATSAPP_TOKEN", ""),
        phone_number_id=os.environ.get("WHATSAPP_PHONE_NUMBER_ID", ""),
        phone_prefix="1",  # Use "91" for India, "1" for US, "44" for UK, etc.
    ),
    memory=True,
)
agent.run()
```

### Direct Client & Phone Normalization Check

Use `WhatsAppClient` standalone to normalize numbers across country prefixes (the `5–9` leading-digit check applies only when `phone_prefix == "91"`):

```python
from edgevoiceai import WhatsAppClient, WhatsAppConfig

client = WhatsAppClient(WhatsAppConfig(phone_prefix="1"))
normalized = client.normalize_phone("+1 (415) 555-2671")  # -> "14155552671"
```

---

## WhatsAppConfig, Client & Tool

::: edgevoiceai.notifications.whatsapp
    options:
      show_root_heading: true
      members:
        - WhatsAppConfig
        - WhatsAppClient
        - WhatsAppNotificationTool

---

## TwoTurnConfirmationNotificationTool

::: edgevoiceai.tools.notification_tool
    options:
      show_root_heading: true
      members:
        - TwoTurnConfirmationNotificationTool
