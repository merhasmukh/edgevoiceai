"""
Example 08 — Topic Guardrails & Farewell Detection
====================================================
Restrict the agent to specific topics and auto-end the session
when the user says goodbye.

Requirements:
    pip install edgevoiceai
    export GEMINI_API_KEY="your-key-here"

Run:
    python examples/08_guardrails.py
"""

from edgevoiceai import FarewellDetector, TopicGuard, VoiceAgent

# Only allow questions about cooking
topic_guard = TopicGuard(
    domain_name="Cooking",
    allowed_keywords=["cooking", "recipes", "food", "ingredients", "kitchen", "chef"],
    default_rejection_message=(
        "I'm your cooking assistant and can only help with food and recipe questions. "
        "What would you like to cook today?"
    ),
)

# Detect when user says bye/thanks/goodbye to end session
farewell_detector = FarewellDetector(
    farewell_phrases=["goodbye", "bye", "thank you", "that's all", "exit", "quit"],
    gratitude_phrases=["thanks", "thank you", "appreciate it"],
)

agent = VoiceAgent(
    system_instruction=(
        "You are an expert cooking assistant. "
        "Help users with recipes, cooking techniques, and ingredient substitutions. "
        "Keep answers practical and under 3 sentences."
    ),
    topic_guard=topic_guard,
    farewell_detector=farewell_detector,
)

agent.run()
