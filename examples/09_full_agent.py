"""
Example 09 — Full-Featured Agent
==================================
Combines tools, memory, RAG knowledge base, guardrails,
and WhatsApp notifications in one production-ready setup.

Requirements:
    pip install edgevoiceai
    export GEMINI_API_KEY="your-key-here"
    export WHATSAPP_TOKEN="..."         # optional
    export WHATSAPP_PHONE_ID="..."      # optional

Run:
    python examples/09_full_agent.py
"""

import asyncio
import os

from edgevoiceai import (
    FarewellDetector,
    GeminiEmbeddings,
    InMemoryVectorStore,
    KnowledgeBaseTool,
    RAGRetriever,
    SQLiteMemoryStore,
    ToolRegistry,
    TopicGuard,
    VoiceAgent,
    WhatsAppConfig,
    tool,
)

# ── Knowledge Base ─────────────────────────────────────────────────────────────
FAQ = [
    "Our store is open Monday to Saturday, 9 AM to 6 PM.",
    "We offer free shipping on orders above ₹500.",
    "Returns are accepted within 30 days with original packaging.",
    "Customer support is available at support@example.com or call 1800-XXX-XXXX.",
    "We accept UPI, credit card, debit card, and cash on delivery.",
    "Delivery typically takes 3-5 business days across India.",
]

FAQ_TITLES = [
    "Store Hours", "Shipping Policy", "Return Policy",
    "Contact Info", "Payment Methods", "Delivery Time",
]


@tool
def check_order_status(order_id: str) -> str:
    """Checks the current status of a customer order.

    Args:
        order_id: The order ID provided at checkout (e.g. 'ORD-12345').
    """
    # Simulate order lookup — replace with real DB query
    statuses = {"ORD-001": "Shipped", "ORD-002": "Delivered", "ORD-003": "Processing"}
    status = statuses.get(order_id.upper(), "Order not found")
    return f"Order {order_id}: {status}"


@tool
async def get_product_info(product_name: str) -> str:
    """Retrieves price and availability for a product.

    Args:
        product_name: Name or partial name of the product.
    """
    # Simulate product catalog — replace with real DB/API
    catalog = {
        "headphones": "₹2,499 — In stock (delivery in 2 days)",
        "keyboard": "₹1,799 — In stock",
        "mouse": "₹999 — Low stock (3 left)",
        "webcam": "₹3,299 — Out of stock",
    }
    for key, info in catalog.items():
        if key in product_name.lower():
            return f"{product_name}: {info}"
    return f"Product '{product_name}' not found in catalog."


async def build_agent() -> VoiceAgent:
    api_key = os.environ.get("GEMINI_API_KEY", "")

    # RAG
    embeddings = GeminiEmbeddings(api_key=api_key)
    store = InMemoryVectorStore()
    retriever = RAGRetriever(embedding_model=embeddings, vector_store=store)
    print("📚 Indexing FAQ knowledge base…")
    await retriever.add_texts(texts=FAQ, titles=FAQ_TITLES)
    print("✅ Ready.")

    faq_tool = KnowledgeBaseTool(
        name="search_store_faq",
        description="Searches store FAQ for shipping, returns, payment, and policies.",
        parameters_schema={
            "type": "OBJECT",
            "properties": {
                "query": {"type": "STRING", "description": "Customer question"}
            },
            "required": ["query"],
        },
        retriever_func=retriever,
    )

    registry = ToolRegistry([faq_tool, check_order_status, get_product_info])

    # WhatsApp (optional)
    wa_token = os.environ.get("WHATSAPP_TOKEN")
    whatsapp = (
        WhatsAppConfig(
            token=wa_token,
            phone_number_id=os.environ.get("WHATSAPP_PHONE_ID", ""),
        )
        if wa_token
        else None
    )

    return VoiceAgent(
        system_instruction=(
            "You are a friendly customer support agent for an online electronics store. "
            "Help customers with order status, product info, and store policies. "
            "Be concise and professional. Always confirm before sending WhatsApp messages."
        ),
        tools=registry,
        memory=SQLiteMemoryStore(db_path="customer_sessions.db"),
        topic_guard=TopicGuard(
            domain_name="Electronics Store Support",
            allowed_keywords=[
                "order", "product", "delivery", "return", "payment",
                "shipping", "support", "price", "stock", "availability",
            ],
            default_rejection_message=(
                "I'm here to help with your orders and product questions. "
                "Is there something about your purchase I can assist with?"
            ),
        ),
        farewell_detector=FarewellDetector(),
        whatsapp=whatsapp,
    )


async def main() -> None:
    agent = await build_agent()
    await agent.run_edge()


if __name__ == "__main__":
    asyncio.run(main())
