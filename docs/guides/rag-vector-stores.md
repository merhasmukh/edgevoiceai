# RAG & Vector Database Stores

Retrieval-Augmented Generation (RAG) lets your Voice AI assistant query authoritative knowledge bases, documentation, and policies without hallucinating facts.

`edgevoiceai` provides a unified RAG abstraction with plug-and-play vector databases and built-in offline fallbacks.

---

## 1. Architecture

```mermaid
flowchart LR
    UserQuery["User Voice Query\n('How to prune apple trees?')"] --> Embeddings["GeminiEmbeddings\n(dense vectors)"]
    Embeddings --> Retriever["RAGRetriever"]
    Retriever --> PrimaryStore["Primary Vector Store\n(Pinecone / Qdrant)"]
    PrimaryStore -.->|Offline / No Matches| FallbackStore["Fallback Store\n(InMemoryVectorStore + Keyword)"]
    Retriever --> KBTool["KnowledgeBaseTool\n(Context + JIT Instruction)"]
    KBTool --> GeminiLive["Gemini Live Response\n(1-2 Concise Spoken Sentences)"]
```

---

## 2. Quickest start: `KnowledgeBaseTool.from_texts()`

Index plain text documents and get a ready-to-use tool in one `await` call — no manual chunking, embedding, or schema writing:

```python
from edgevoiceai import KnowledgeBaseTool, VoiceAgent

kb = await KnowledgeBaseTool.from_texts(
    texts=[
        "Customers can return unopened products within 30 days for a full refund.",
        "Live support is available Monday to Friday, 9 AM to 6 PM EST.",
        "We accept UPI, credit card, debit card, and cash on delivery.",
    ],
    titles=["Return Policy", "Support Hours", "Payment Methods"],
    name="search_company_knowledge",
    description="Searches company documentation, return policies, and support hours.",
    # api_key="..."  # or omit — reads GEMINI_API_KEY env var
)

agent = VoiceAgent(
    system_instruction="You are a customer support assistant.",
    tools=[kb],
)
agent.run()
```

> [!TIP]
> `from_texts()` uses `InMemoryVectorStore` and `GeminiEmbeddings` internally. For large-scale or persistent use, build the retriever manually and use `retriever.as_tool()`.

---

## 3. `retriever.as_tool()` — Wrap any retriever

If you've already built a `RAGRetriever` (e.g. with Qdrant or Pinecone), wrap it in one line:

```python
from edgevoiceai import GeminiEmbeddings, QdrantVectorStore, RAGRetriever, VoiceAgent

embeddings = GeminiEmbeddings()
store = QdrantVectorStore(host="localhost", port=6333, collection_name="faq")
retriever = RAGRetriever(embedding_model=embeddings, vector_store=store)

tool = retriever.as_tool(
    name="search_faq",
    description="Searches the company FAQ database.",
)

agent = VoiceAgent(tools=[tool])
agent.run()
```

---

## 4. `retriever.add_texts()` — Index documents

Index plain text into any vector store in one call:

```python
from edgevoiceai import GeminiEmbeddings, InMemoryVectorStore, RAGRetriever

retriever = RAGRetriever(
    embedding_model=GeminiEmbeddings(),
    vector_store=InMemoryVectorStore(),
)

await retriever.add_texts(
    texts=[
        "Tomatoes need 6-8 hours of direct sunlight daily.",
        "Water deeply 2-3 times per week; avoid wetting leaves.",
        "Apply neem oil spray to control aphids and whiteflies.",
    ],
    titles=["Sunlight", "Watering", "Pest Control"],
    metadata=[
        {"crop": "tomato", "category": "growing"},
        {"crop": "tomato", "category": "irrigation"},
        {"crop": "tomato", "category": "pests"},
    ],
)

tool = retriever.as_tool(name="search_farming_knowledge")
```

---

## 5. Full manual setup (maximum control)

For fine-grained control over `DocumentChunk` metadata, scores, and upsert:

```python
import asyncio
from edgevoiceai import (
    DocumentChunk,
    GeminiEmbeddings,
    InMemoryVectorStore,
    KnowledgeBaseTool,
    RAGRetriever,
)

async def setup_rag(api_key: str) -> KnowledgeBaseTool:
    embeddings = GeminiEmbeddings(api_key=api_key)
    store = InMemoryVectorStore()

    docs = [
        DocumentChunk(id="p1", title="Return Policy",
                      text="Unopened products returnable within 30 days."),
        DocumentChunk(id="p2", title="Support Hours",
                      text="Live support Mon–Fri, 9 AM–6 PM EST."),
    ]
    vectors = await embeddings.embed_batch([d.text for d in docs])
    await store.upsert(docs, vectors)

    retriever = RAGRetriever(
        embedding_model=embeddings,
        vector_store=store,
        default_limit=2,
    )

    return KnowledgeBaseTool(
        name="search_company_knowledge",
        description="Searches company documentation.",
        parameters_schema={
            "type": "OBJECT",
            "properties": {"query": {"type": "STRING", "description": "The search question."}},
            "required": ["query"],
        },
        retriever_func=retriever,
    )
```

---

## 6. Choosing a vector store

| Vector Store | Class | Persistence | Ideal For |
|---|---|---|---|
| **In-Memory** | `InMemoryVectorStore` | Ephemeral | Testing, offline edge devices, small KBs |
| **Qdrant** | `QdrantVectorStore` | On-premise / Cloud | Self-hosted, high-throughput |
| **Pinecone** | `PineconeVectorStore` | Managed Cloud | Fully managed production |

```python
# Qdrant
from edgevoiceai import QdrantVectorStore
store = QdrantVectorStore(host="localhost", port=6333, collection_name="my_kb")

# Pinecone
from edgevoiceai import PineconeVectorStore
store = PineconeVectorStore(api_key="pinecone-key", index_name="my-index")
```

---

## 7. Offline fallback & keyword search

If the primary cloud store is unreachable or returns no results, `RAGRetriever` falls back to an in-memory store and runs keyword matching:

```python
retriever = RAGRetriever(
    embedding_model=embeddings,
    vector_store=cloud_store,
    fallback_store=in_memory_store,   # triggered automatically on empty results
)
```

---

## 8. Configurable embedding dimensions

`GeminiEmbeddings` supports any output dimensionality — the dimension is correctly propagated through `embed_text`, `embed_query`, and `embed_batch`:

```python
embeddings = GeminiEmbeddings(
    model="gemini-embedding-001",
    dimension=512,   # any supported dimension — not hardcoded to 768
)
```

---

## 9. High-throughput batch ingestion

For large document sets, `embed_batch` chunks the input automatically and applies exponential backoff on HTTP 429 rate limits:

```python
chunk_texts = [c.text for c in document_chunks]
vectors = await embeddings.embed_batch(chunk_texts, batch_size=20)
await store.upsert(document_chunks, vectors)
```

---

## 10. Query normalization hook

Plug in domain-specific preprocessing (transliteration, synonym expansion, medical codes):

```python
def normalize_query(raw: str) -> str:
    return transliterate_or_expand_synonyms(raw)

retriever = RAGRetriever(
    embedding_model=embeddings,
    vector_store=store,
    query_normalizer=normalize_query,
)
```

---

## 11. Store lifecycle & delta-sync

```python
# Collection stats
stats = await store.get_stats()
# => {"status": "online", "points_count": 750, "vector_size": 768}

# Delete specific chunks
await store.delete_points(["chunk_uuid_1", "chunk_uuid_2"])

# Purge by metadata filter
await store.delete_by_filter({"source_file": "obsolete_guide.pdf"})
```
