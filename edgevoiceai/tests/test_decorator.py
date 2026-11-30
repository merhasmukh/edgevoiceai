"""
Tests for the @tool decorator, FunctionTool, simplified VoiceAgent init,
agent.run(), and agent.tool() instance decorator.
"""

from __future__ import annotations

import asyncio
import os
from typing import Optional

import pytest

from edgevoiceai import VoiceAgent, tool, FunctionTool
from edgevoiceai.tools.base import ToolExecutionContext, ToolResult
from edgevoiceai.tools.decorator import _python_type_to_schema, _is_optional_annotation
from edgevoiceai.tools.registry import ToolRegistry


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_context() -> ToolExecutionContext:
    return ToolExecutionContext(session_id="test")


# ---------------------------------------------------------------------------
# 1.  @tool on a sync function — name / description / schema inference
# ---------------------------------------------------------------------------

@tool
def add_numbers(a: int, b: int) -> int:
    """Adds two integers and returns the result."""
    return a + b


def test_tool_sync_name():
    assert add_numbers.name == "add_numbers"


def test_tool_sync_description():
    assert "Adds two integers" in add_numbers.description


def test_tool_sync_schema_properties():
    props = add_numbers.parameters_schema["properties"]
    assert props["a"]["type"] == "INTEGER"
    assert props["b"]["type"] == "INTEGER"


def test_tool_sync_schema_required():
    assert "a" in add_numbers.parameters_schema["required"]
    assert "b" in add_numbers.parameters_schema["required"]


def test_function_tool_callable_directly():
    """FunctionTool.__call__ must invoke the underlying function normally."""
    result = add_numbers(3, 4)
    assert result == 7


@pytest.mark.asyncio
async def test_tool_sync_execute():
    ctx = _make_context()
    result = await add_numbers.execute({"a": 10, "b": 5}, ctx)
    assert isinstance(result, ToolResult)
    assert result.status == "success"
    assert "15" in (result.message or "")


# ---------------------------------------------------------------------------
# 2.  @tool on an async function
# ---------------------------------------------------------------------------

@tool
async def async_greet(name: str) -> str:
    """Greets a person by name asynchronously."""
    return f"Hello, {name}!"


def test_tool_async_name():
    assert async_greet.name == "async_greet"


@pytest.mark.asyncio
async def test_tool_async_execute():
    ctx = _make_context()
    result = await async_greet.execute({"name": "Alice"}, ctx)
    assert result.status == "success"
    assert "Alice" in (result.message or "")


# ---------------------------------------------------------------------------
# 3.  @tool(prompt_instruction=...) — decorator with arguments
# ---------------------------------------------------------------------------

@tool(prompt_instruction="Always confirm before booking.")
async def book_slot(date: str, time: str) -> str:
    """Books a time slot on a given date."""
    return f"Booked {date} at {time}"


def test_tool_with_args_prompt_instruction():
    assert book_slot.prompt_instruction == "Always confirm before booking."


def test_tool_with_args_schema():
    props = book_slot.parameters_schema["properties"]
    assert "date" in props
    assert "time" in props


# ---------------------------------------------------------------------------
# 4.  Optional parameter not in `required`
# ---------------------------------------------------------------------------

@tool
def optional_param(city: str, state: Optional[str] = None) -> str:
    """Gets weather for a city."""
    return city


def test_optional_not_in_required():
    schema = optional_param.parameters_schema
    required = schema.get("required", [])
    assert "city" in required
    assert "state" not in required


# ---------------------------------------------------------------------------
# 5.  _python_type_to_schema helpers
# ---------------------------------------------------------------------------

def test_schema_int():
    assert _python_type_to_schema(int) == {"type": "INTEGER"}


def test_schema_bool():
    assert _python_type_to_schema(bool) == {"type": "BOOLEAN"}


def test_schema_float():
    assert _python_type_to_schema(float) == {"type": "NUMBER"}


def test_schema_str():
    assert _python_type_to_schema(str) == {"type": "STRING"}


def test_is_optional_annotation():
    assert _is_optional_annotation(Optional[str]) is True
    assert _is_optional_annotation(str) is False


# ---------------------------------------------------------------------------
# 6.  ToolRegistry accepts plain callables
# ---------------------------------------------------------------------------

def plain_function(x: str) -> str:
    """A plain Python function used as a tool."""
    return x.upper()


def test_registry_accepts_callable():
    registry = ToolRegistry([plain_function])
    assert registry.has_tool("plain_function")


def test_registry_register_callable():
    registry = ToolRegistry()
    registry.register(plain_function)
    assert registry.has_tool("plain_function")


def test_registry_register_function_tool():
    registry = ToolRegistry()
    registry.register(add_numbers)
    assert registry.has_tool("add_numbers")


# ---------------------------------------------------------------------------
# 7.  Simplified VoiceAgent init — flat kwargs, no explicit config
# ---------------------------------------------------------------------------

def test_voice_agent_flat_kwargs():
    """VoiceAgent should accept api_key / system_instruction as flat kwargs."""
    agent = VoiceAgent(api_key="test_key", system_instruction="You are helpful.")
    assert agent.config.api_key == "test_key"
    assert agent.config.system_instruction == "You are helpful."


def test_voice_agent_tools_list():
    """VoiceAgent should accept a plain list of functions as tools."""
    agent = VoiceAgent(api_key="test_key", tools=[add_numbers, async_greet])
    assert agent.tools.has_tool("add_numbers")
    assert agent.tools.has_tool("async_greet")


def test_voice_agent_memory_true():
    """VoiceAgent(memory=True) should auto-create InMemoryMemoryStore."""
    from edgevoiceai.memory.stores.memory import InMemoryMemoryStore
    agent = VoiceAgent(api_key="test_key", memory=True)
    assert isinstance(agent.memory, InMemoryMemoryStore)


def test_voice_agent_memory_false():
    """VoiceAgent(memory=False) should leave memory as None."""
    agent = VoiceAgent(api_key="test_key", memory=False)
    assert agent.memory is None


def test_voice_agent_config_still_works():
    """Existing VoiceConfig-based init must remain backward-compatible."""
    from edgevoiceai import VoiceConfig
    cfg = VoiceConfig(api_key="cfg_key", system_instruction="Old style")
    agent = VoiceAgent(config=cfg)
    assert agent.config.api_key == "cfg_key"


# ---------------------------------------------------------------------------
# 8.  agent.tool() instance decorator
# ---------------------------------------------------------------------------

def test_agent_tool_decorator():
    agent = VoiceAgent(api_key="test_key")

    @agent.tool()
    def tell_joke() -> str:
        """Tells a programming joke."""
        return "Why do programmers prefer dark mode? Because light attracts bugs!"

    assert agent.tools.has_tool("tell_joke")


def test_agent_tool_decorator_callable():
    agent = VoiceAgent(api_key="test_key")

    @agent.tool()
    async def ping() -> str:
        """Pings the agent."""
        return "pong"

    assert asyncio.iscoroutinefunction(ping.func)


# ---------------------------------------------------------------------------
# 9.  ToolExecutionContext auto-injection via `context` param name
# ---------------------------------------------------------------------------

@tool
async def echo_session(message: str, context: ToolExecutionContext) -> str:
    """Echoes a message with the session ID."""
    return f"{context.session_id}: {message}"


def test_context_param_not_in_schema():
    props = echo_session.parameters_schema.get("properties", {})
    assert "context" not in props


@pytest.mark.asyncio
async def test_context_auto_injected():
    ctx = _make_context()
    result = await echo_session.execute({"message": "hello"}, ctx)
    assert "test: hello" in (result.message or "")


# ---------------------------------------------------------------------------
# 10. FunctionTool returning a dict gets wrapped into ToolResult.data
# ---------------------------------------------------------------------------

@tool
async def dict_result(query: str) -> dict:
    """Returns structured data."""
    return {"answer": query, "confidence": 0.99}


@pytest.mark.asyncio
async def test_dict_return_wrapped():
    ctx = _make_context()
    result = await dict_result.execute({"query": "sky"}, ctx)
    assert result.status == "success"
    assert result.data is not None
    assert result.data.get("answer") == "sky"


# ---------------------------------------------------------------------------
# 11.  FunctionTool returning a ToolResult passes through unchanged
# ---------------------------------------------------------------------------

@tool
async def already_tool_result(x: str) -> ToolResult:
    """Returns a ToolResult directly."""
    return ToolResult(status="queued", message=f"Queued: {x}")


@pytest.mark.asyncio
async def test_toolresult_passthrough():
    ctx = _make_context()
    result = await already_tool_result.execute({"x": "job1"}, ctx)
    assert result.status == "queued"
    assert "job1" in result.message


# ---------------------------------------------------------------------------
# 12.  RAG helpers: add_texts, as_tool, KnowledgeBaseTool.from_texts
# ---------------------------------------------------------------------------

class _FakeEmbeddings:
    async def embed_text(self, text: str) -> list[float]:
        return [1.0, 0.0] if "tomato" in text.lower() else [0.0, 1.0]

    async def embed_query(self, query: str) -> list[float]:
        return await self.embed_text(query)

    async def embed_batch(self, texts: list[str], batch_size: int = 20) -> list[list[float]]:
        return [await self.embed_text(t) for t in texts]


@pytest.mark.asyncio
async def test_rag_add_texts_and_as_tool():
    from edgevoiceai import InMemoryVectorStore, KnowledgeBaseTool, RAGRetriever

    store = InMemoryVectorStore()
    retriever = RAGRetriever(embedding_model=_FakeEmbeddings(), vector_store=store)  # type: ignore[arg-type]
    await retriever.add_texts(
        ["Tomatoes need 25mm water per week.", "Apples grow in cool climates."],
        titles=["Tomatoes", "Apples"],
    )
    stats = await store.get_stats()
    assert stats["points_count"] == 2

    kb_tool = retriever.as_tool(name="farm_kb", description="Searches farm facts.")
    assert isinstance(kb_tool, KnowledgeBaseTool)
    assert kb_tool.name == "farm_kb"

    res = await kb_tool.execute({"query": "tomato"}, _make_context())
    assert res.status == "success"
    assert "Tomatoes" in res.data["results"]


@pytest.mark.asyncio
async def test_knowledge_base_from_texts(monkeypatch):
    from edgevoiceai import KnowledgeBaseTool
    from edgevoiceai.rag.embeddings.gemini import GeminiEmbeddings

    async def _mock_embed_batch(self, texts: list[str], batch_size: int = 20) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]

    async def _mock_embed_query(self, query: str) -> list[float]:
        return [1.0, 0.0]

    monkeypatch.setattr(GeminiEmbeddings, "embed_batch", _mock_embed_batch)
    monkeypatch.setattr(GeminiEmbeddings, "embed_query", _mock_embed_query)

    kb = await KnowledgeBaseTool.from_texts(
        texts=["Free shipping over $50."],
        titles=["Shipping"],
        api_key="dummy_key",
        name="faq_kb",
    )
    assert kb.name == "faq_kb"
    res = await kb.execute({"query": "shipping"}, _make_context())
    assert res.status == "success"
    assert "Free shipping" in res.data["results"]


# ---------------------------------------------------------------------------
# 13.  VoiceConfig env fallback & WhatsApp format-agnostic phone normalization
# ---------------------------------------------------------------------------

def test_voice_config_env_fallback(monkeypatch):
    from edgevoiceai import VoiceConfig

    monkeypatch.setenv("GEMINI_API_KEY", "env_secret_key")
    cfg = VoiceConfig()
    assert cfg.api_key == "env_secret_key"


def test_whatsapp_normalize_phone_international():
    from edgevoiceai import WhatsAppClient, WhatsAppConfig

    us_client = WhatsAppClient(WhatsAppConfig(phone_prefix="1"))
    # US numbers often start with 2, 3, or 4 (blocked under India-only 5-9 guard)
    assert us_client.normalize_phone("+1 (415) 555-2671") == "14155552671"
    assert us_client.normalize_phone("2125550199") == "12125550199"

    in_client = WhatsAppClient(WhatsAppConfig(phone_prefix="91"))
    assert in_client.normalize_phone("9876543211") == "919876543211"
    assert in_client.normalize_phone("2125550199") == ""

