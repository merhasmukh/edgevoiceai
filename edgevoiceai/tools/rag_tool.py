"""
Retrieval-Augmented Generation (RAG) tool for Voice AI.
Supports topic guardrails, semantic search, verified link enrichment,
media availability notifications, and turn-efficient JIT instructions.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Callable, Coroutine, Dict, List, Optional, Sequence, Tuple, Union
from edgevoiceai.rag.chunk import DocumentChunk
from edgevoiceai.tools.base import BaseTool, ToolResult, ToolExecutionContext

_logger = logging.getLogger("edgevoiceai.tools.rag")


class KnowledgeBaseTool(BaseTool):
    """
    Modular RAG tool querying a vector database with guardrail filtering and JIT guidance.
    """

    def __init__(
        self,
        name: str,
        description: str,
        parameters_schema: Dict[str, Any],
        retriever_func: Callable[..., Coroutine[Any, Any, Sequence[Union[Dict[str, Any], DocumentChunk]] | Sequence[Any]]],
        topic_guard_func: Optional[Callable[[str], Tuple[bool, str]]] = None,
        query_param: str = "query",
        limit: int = 3,
        score_threshold: float = 0.45,
        media_directory: str = "audio_experiences",
        resource_enricher_func: Optional[Callable[[str, List[Dict[str, Any]]], str]] = None,
        jit_instruction_builder: Optional[Callable[[str, List[Dict[str, Any]]], str]] = None,
        default_jit_instruction: Optional[str] = None,
        no_results_message: Optional[str] = None,
        prompt_instruction: Optional[str] = None,
    ):
        self._name = name
        self._description = description
        self._parameters_schema = parameters_schema
        self.retriever_func = retriever_func
        self.topic_guard_func = topic_guard_func
        self.query_param = query_param
        self.limit = limit
        self.score_threshold = score_threshold
        self.media_directory = media_directory
        self.resource_enricher_func = resource_enricher_func
        self.jit_instruction_builder = jit_instruction_builder
        self.default_jit_instruction = default_jit_instruction or (
            "Based on the retrieved knowledge, answer the user's question clearly and concisely in 2-3 spoken sentences. "
            "Do not cite technical URLs or mention internal systems ('database', 'knowledge base') aloud."
        )
        self.no_results_message = no_results_message or (
            "No specific knowledge found on this topic. "
            "Please politely inform the user that this information is currently not available in the database."
        )
        self._prompt_instruction = prompt_instruction or (
            f"• KNOWLEDGE RETRIEVAL RULE (`{self._name}`):\n"
            f"  1. When the user asks factual, domain, or technical questions, call `{self._name}` to retrieve relevant knowledge.\n"
            "  2. Base your response strictly on the retrieved knowledge without inventing facts.\n"
            "  3. Synthesize the answer concisely in a natural conversational voice (1-3 sentences)."
        )

    @property
    def name(self) -> str:
        return self._name

    @property
    def description(self) -> str:
        return self._description

    @property
    def parameters_schema(self) -> Dict[str, Any]:
        return self._parameters_schema

    @property
    def prompt_instruction(self) -> Optional[str]:
        return self._prompt_instruction

    # ── Factory helpers ──────────────────────────────────────────────────────

    @classmethod
    async def from_texts(
        cls,
        texts: List[str],
        api_key: Optional[str] = None,
        name: str = "search_knowledge",
        description: str = "Searches the knowledge base for relevant information.",
        titles: Optional[List[str]] = None,
        metadata: Optional[List[Dict[str, Any]]] = None,
        query_param: str = "query",
        prompt_instruction: Optional[str] = None,
        **kwargs: Any,
    ) -> "KnowledgeBaseTool":
        """
        One-call factory: embed ``texts`` into an in-memory vector store and
        return a ready-to-use ``KnowledgeBaseTool``.

        Eliminates the manual ``GeminiEmbeddings → InMemoryVectorStore →
        RAGRetriever → add_texts → KnowledgeBaseTool`` boilerplate for the
        common 80 % use-case.

        Args:
            texts: Plain text documents to index.
            api_key: Gemini API key.  Falls back to ``GEMINI_API_KEY`` env var.
            name: Tool name exposed to the LLM.
            description: Tool description exposed to the LLM.
            titles: Optional titles for each document (parallel to ``texts``).
            metadata: Optional metadata dicts for each document.
            query_param: Name of the query parameter in the JSON schema.
            prompt_instruction: Custom system prompt instruction for this tool.
            **kwargs: Extra keyword arguments forwarded to ``KnowledgeBaseTool.__init__``.

        Returns:
            A fully-indexed ``KnowledgeBaseTool`` instance.

        Example::

            kb = await KnowledgeBaseTool.from_texts(
                texts=["Tomatoes need 25 mm of water per week.", "Apply neem oil for pests."],
                titles=["Water", "Pest Control"],
                name="farming_kb",
                description="Searches farming knowledge.",
            )
            agent = VoiceAgent(tools=[kb])
        """
        import os
        from edgevoiceai.rag.embeddings.gemini import GeminiEmbeddings
        from edgevoiceai.rag.stores.memory import InMemoryVectorStore
        from edgevoiceai.rag.retriever import RAGRetriever

        resolved_key = api_key or os.environ.get("GEMINI_API_KEY", "")
        embeddings = GeminiEmbeddings(api_key=resolved_key)
        store = InMemoryVectorStore()
        retriever = RAGRetriever(embedding_model=embeddings, vector_store=store)
        await retriever.add_texts(texts=texts, titles=titles, metadata=metadata)

        parameters_schema: Dict[str, Any] = {
            "type": "OBJECT",
            "properties": {
                query_param: {
                    "type": "STRING",
                    "description": "The user's question to search for.",
                }
            },
            "required": [query_param],
        }

        return cls(
            name=name,
            description=description,
            parameters_schema=parameters_schema,
            retriever_func=retriever,
            query_param=query_param,
            prompt_instruction=prompt_instruction,
            **kwargs,
        )


    async def execute(self, args: Dict[str, Any], context: ToolExecutionContext) -> ToolResult:
        query = args.get(self.query_param, "")
        _logger.debug("[%s] Searching knowledge base for: '%s'", self.name, query)

        # ── 1. Topic Guardrail Check ──────────────────────────────────────────
        if self.topic_guard_func:
            is_related, off_topic_msg = self.topic_guard_func(query)
            if not is_related:
                _logger.info("[%s] Off-topic query blocked: '%s'", self.name, query)
                return ToolResult(
                    status="off_topic",
                    message=off_topic_msg,
                )

        # ── 2. Vector Search Retrieval ────────────────────────────────────────
        matches: List[Dict[str, Any]] = []
        try:
            raw_matches = await self.retriever_func(query, limit=self.limit, score_threshold=self.score_threshold)
            matches = [
                m.to_dict() if isinstance(m, DocumentChunk) else (m if isinstance(m, dict) else {"text": str(m)})
                for m in (raw_matches or [])
            ]
        except Exception as exc:
            _logger.warning("[%s] Vector search error: %s", self.name, exc)
            return ToolResult(
                status="error",
                message=f"Search error: {exc}",
            )

        client_evt: Optional[Dict[str, Any]] = None
        queued_audio: Optional[str] = None

        if matches:
            vstore_name = matches[0].get("vector_store", "Vector Store")
            _logger.debug("[%s] Retrieved %d chunks from %s.", self.name, len(matches), vstore_name)
            results_text = "\n\n".join([
                f"- [{m.get('title', '')}]: {m.get('text', '')}"
                for m in matches
            ])

            # Check if any result has an associated audio file that exists on disk
            for m in matches:
                audio_url = m.get("audio_url")
                if audio_url:
                    chk_fn = audio_url.replace("\\", "/").split("/")[-1]
                    chk_fp = os.path.join(self.media_directory, chk_fn)
                    if os.path.isfile(chk_fp):
                        client_evt = {
                            "type": "experience_available",
                            "speaker_name": m.get("speaker_name", m.get("farmer_name", "")),
                            "district": m.get("district", ""),
                            "audio_url": audio_url,
                            "experience_years": m.get("experience_years", ""),
                        }
                        queued_audio = audio_url
                        break

            # ── 3. Resource Enrichment (e.g., official book PDFs, verified videos) ──
            if self.resource_enricher_func:
                enrichment = self.resource_enricher_func(query, matches)
                if enrichment:
                    results_text += enrichment

            # ── 4. JIT Instruction Construction ──────────────────────────────
            if self.jit_instruction_builder:
                jit_inst = self.jit_instruction_builder(query, matches)
            else:
                jit_inst = self.default_jit_instruction

            return ToolResult(
                status="success",
                data={"results": results_text},
                jit_instruction=jit_inst,
                client_event=client_evt,
                queued_audio_url=queued_audio,
            )
        else:
            _logger.debug("[%s] No matches found for: '%s'", self.name, query)
            if self.jit_instruction_builder:
                jit_inst = self.jit_instruction_builder(query, [])
            else:
                jit_inst = "Politely and naturally state that this specific information is currently not available. Do not mention internal technical terms aloud."

            return ToolResult(
                status="no_results",
                data={"results": self.no_results_message},
                jit_instruction=jit_inst,
            )
