"""
Example 04 — RAG Knowledge Base
=================================
Give the agent a knowledge base of plain text documents.
The agent can semantically search them in real-time during conversation.

Requirements:
    pip install edgevoiceai
    export GEMINI_API_KEY="your-key-here"

Run:
    python examples/04_rag_knowledge_base.py
"""

import asyncio
import os

from edgevoiceai import (
    GeminiEmbeddings,
    InMemoryVectorStore,
    RAGRetriever,
    VoiceAgent,
)

# ── 1. Your knowledge documents ───────────────────────────────────────────────
DOCUMENTS = [
    "Tomato plants need 6-8 hours of direct sunlight per day.",
    "Water tomatoes deeply 2-3 times per week; avoid wetting the leaves.",
    "Apply a balanced NPK fertilizer (10-10-10) every 2 weeks during growing season.",
    "Common tomato pests: aphids, whiteflies, and tomato hornworms.",
    "Neem oil spray is an effective organic remedy for aphids and whiteflies.",
    "Tomato blight is a fungal disease; remove affected leaves immediately.",
    "Optimal soil pH for tomatoes is between 6.0 and 6.8.",
    "Mulching around tomato plants helps retain moisture and suppress weeds.",
]

TITLES = [
    "Sunlight Requirements",
    "Watering Schedule",
    "Fertilizer Guide",
    "Common Pests",
    "Organic Pest Control",
    "Disease Management",
    "Soil pH",
    "Mulching Tips",
]


async def setup_agent() -> VoiceAgent:
    api_key = os.environ.get("GEMINI_API_KEY", "")

    # ── 2. Build the RAG retriever ────────────────────────────────────────────
    embeddings = GeminiEmbeddings(api_key=api_key)
    store = InMemoryVectorStore()
    retriever = RAGRetriever(embedding_model=embeddings, vector_store=store)

    # ── 3. Index documents (one line!) ────────────────────────────────────────
    print("📚 Indexing knowledge base…")
    await retriever.add_texts(texts=DOCUMENTS, titles=TITLES)
    print(f"✅ Indexed {len(DOCUMENTS)} documents.")

    # ── 4. Wrap in a KnowledgeBaseTool (one line!) ────────────────────────────
    kb_tool = retriever.as_tool(
        name="search_farming_knowledge",
        description="Searches expert tomato farming knowledge to answer user questions.",
    )

    return VoiceAgent(
        system_instruction=(
            "You are an expert tomato farming advisor. "
            "Always search the knowledge base before answering farming questions. "
            "Speak naturally in 2-3 sentences."
        ),
        tools=[kb_tool],
    )


async def main() -> None:
    agent = await setup_agent()
    await agent.run_edge()


if __name__ == "__main__":
    asyncio.run(main())
