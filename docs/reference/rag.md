# RAG & Embeddings Reference

This section documents the Retrieval-Augmented Generation (RAG) pipeline: `DocumentChunk`, `RAGRetriever` (with `add_texts()` and `as_tool()`), vector store adapters, and `GeminiEmbeddings`.

---

## Quick Usage Examples

### One-Call Setup (`KnowledgeBaseTool.from_texts`)

For quick knowledge bases, `KnowledgeBaseTool.from_texts()` embeds plain text strings into an `InMemoryVectorStore` and returns a ready-to-register tool:

```python
from edgevoiceai import KnowledgeBaseTool, VoiceAgent

kb_tool = await KnowledgeBaseTool.from_texts(
    texts=[
        "Store hours are Monday to Saturday, 9 AM to 6 PM.",
        "Returns are accepted within 30 days with original packaging.",
    ],
    titles=["Hours", "Returns"],
    name="search_faq",
    description="Answers questions about store hours and returns.",
)

agent = VoiceAgent(tools=[kb_tool])
```

### Retriever with `add_texts()` & `as_tool()`

When using a custom vector backend (e.g., Qdrant, Pinecone) or an offline `fallback_store`, configure `RAGRetriever` directly and convert it into a tool with `as_tool()`:

```python
from edgevoiceai import GeminiEmbeddings, InMemoryVectorStore, RAGRetriever

embeddings = GeminiEmbeddings(dimension=768)  # uses GEMINI_API_KEY env var
retriever = RAGRetriever(
    embedding_model=embeddings,
    vector_store=InMemoryVectorStore(),
)

await retriever.add_texts(
    texts=["Apply neem oil spray to control aphids."],
    titles=["Pest Control"],
)

tool = retriever.as_tool(name="farming_kb", description="Searches crop advice.")
```

---

## DocumentChunk

::: edgevoiceai.rag.chunk
    options:
      show_root_heading: true
      members:
        - DocumentChunk

---

## RAGRetriever

Includes `retrieve()`, `add_texts()`, `as_tool()`, `build_context_text()`, and callable interface.

::: edgevoiceai.rag.retriever
    options:
      show_root_heading: true
      members:
        - RAGRetriever

---

## Vector Stores

### BaseVectorStore

::: edgevoiceai.rag.stores.base
    options:
      show_root_heading: true
      members:
        - BaseVectorStore

### InMemoryVectorStore

::: edgevoiceai.rag.stores.memory
    options:
      show_root_heading: true
      members:
        - InMemoryVectorStore

### QdrantVectorStore

::: edgevoiceai.rag.stores.qdrant
    options:
      show_root_heading: true
      members:
        - QdrantVectorStore

### PineconeVectorStore

::: edgevoiceai.rag.stores.pinecone
    options:
      show_root_heading: true
      members:
        - PineconeVectorStore

---

## Embedding Services

### BaseEmbeddingModel

::: edgevoiceai.rag.embeddings.base
    options:
      show_root_heading: true
      members:
        - BaseEmbeddingModel

### GeminiEmbeddings

Supports configurable `dimension` across `embed_text`, `embed_query`, and `embed_batch`.

::: edgevoiceai.rag.embeddings.gemini
    options:
      show_root_heading: true
      members:
        - GeminiEmbeddings
