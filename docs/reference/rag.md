# RAG & Embeddings Reference

This section documents the Retrieval-Augmented Generation (RAG) pipeline, document chunk representation, vector store backends, and embedding generators.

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

Supports configurable `dimension` (not hardcoded to 768) across `embed_text`, `embed_query`, and `embed_batch`.

::: edgevoiceai.rag.embeddings.gemini
    options:
      show_root_heading: true
      members:
        - GeminiEmbeddings
