"""
Example 06 — WhatsApp Notifications
======================================
Let the agent send WhatsApp messages after user confirmation.
The two-turn gate ensures the agent always asks "Should I send this?" first.

Requirements:
    pip install edgevoiceai
    export GEMINI_API_KEY="your-key-here"
    export WHATSAPP_TOKEN="your-meta-whatsapp-token"
    export WHATSAPP_PHONE_ID="your-phone-number-id"

Run:
    python examples/06_whatsapp_notifications.py
"""

import os

from edgevoiceai import VoiceAgent, WhatsAppConfig

whatsapp_cfg = WhatsAppConfig(
    token=os.environ.get("WHATSAPP_TOKEN", ""),
    phone_number_id=os.environ.get("WHATSAPP_PHONE_ID", ""),
    # Optionally specify a fixed recipient:
    # default_recipient_phone="+919876543210",
)

agent = VoiceAgent(
    system_instruction=(
        "You are a helpful assistant. "
        "When the user wants to send a WhatsApp message, use the send_whatsapp_notification tool. "
        "Always confirm the recipient and message content before sending."
    ),
    whatsapp=whatsapp_cfg,
    memory=True,
)

agent.run()
