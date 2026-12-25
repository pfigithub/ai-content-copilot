"""Unit tests for RAG tool runtime context and ModelRouter fallback config propagation."""

import json
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

import app.rag.tools as rag_tools
from app.config import Settings
from app.providers.model_router import ModelRouter
from app.rag.rag_graph import RAGGraph
from app.rag.tools import (
    _get_prior_conversation_history,
    _run_internal_document_search,
    create_internal_document_search_tool,
)


class FakeRetriever:
    """Record retrieval arguments without accessing Qdrant."""

    def __init__(self):
        self.calls = []

    async def retrieve(
        self,
        query,
        k=4,
        score_threshold=None,
        user_id=None,
    ):
        """Record query parameters and return an empty retrieval list."""
        self.calls.append(
            {
                "query": query,
                "k": k,
                "score_threshold": score_threshold,
                "user_id": user_id,
            }
        )
        return []


class FakeContextualizer:
    """Capture the history passed to query contextualization."""

    def __init__(self):
        self.question = None
        self.history = None

    async def contextualize(self, question, history=None):
        """Record the question and prior history and return a fixed query."""
        self.question = question
        self.history = history
        return "standalone retrieval query"


class _FakeToolBoundModel:
    """Minimal chat model stub that records config passed via ModelRouter."""

    def __init__(self, *, response=None, exc: Exception | None = None):
        self.response = response
        self.exc = exc
        self.received_configs: list = []
        self.bound_tools: list | None = None

    def bind_tools(self, tools):
        """Record bound tools and return self so ainvoke captures the call."""
        self.bound_tools = list(tools)
        return self

    async def ainvoke(self, messages, config=None):
        """Capture the RunnableConfig and either raise or return a message."""
        self.received_configs.append(config)
        if self.exc is not None:
            raise self.exc
        return self.response


def _make_router_settings() -> Settings:
    """Build isolated Settings for ModelRouter tests without reading host .env."""
    return Settings(
        _env_file=None,
        gemini_api_key="fake-test-key",
        gemini_model="gemini-3.5-flash-lite",
        ollama_model="llama3.1",
        model_router_primary_cloud="gemini",
        model_router_secondary_cloud="",
        allow_cloud_for_private_docs=False,
        cloud_request_timeout_seconds=5.0,
        ollama_request_timeout_seconds=5.0,
    )


def test_prior_history_excludes_current_user_message():
    """Verify prior-history extraction drops the latest user turn."""
    messages = [
        HumanMessage(content="Previous question"),
        AIMessage(content="Previous answer"),
        HumanMessage(content="Current question"),
    ]

    history = _get_prior_conversation_history(messages)

    assert len(history) == 2
    assert history[0].content == "Previous question"
    assert history[1].content == "Previous answer"


def test_internal_search_tool_hides_runtime_from_model_schema():
    """Ensure LangGraph ToolRuntime is injected internally, not exposed to the LLM."""
    tool = create_internal_document_search_tool(FakeRetriever())

    assert set(tool.args) == {"query"}


@pytest.mark.asyncio
async def test_internal_search_uses_authenticated_tenant_and_history(
    monkeypatch,
):
    """Verify internal search binds the authenticated tenant and prior history."""
    retriever = FakeRetriever()
    contextualizer = FakeContextualizer()

    monkeypatch.setattr(
        rag_tools,
        "QueryContextualizer",
        lambda: contextualizer,
    )
    monkeypatch.setattr(
        rag_tools,
        "EvidenceSufficiencyEvaluator",
        lambda: object(),
    )
    monkeypatch.setattr(
        rag_tools,
        "ResearchQueryPlanner",
        lambda: object(),
    )
    monkeypatch.setattr(
        rag_tools,
        "RAGChain",
        lambda retriever: object(),
    )

    messages = [
        HumanMessage(content="Previous question"),
        AIMessage(content="Previous answer"),
        HumanMessage(content="Current question"),
    ]

    runtime = SimpleNamespace(
        config={
            "configurable": {
                "user_id": "tenant-a",
                "k": 5,
            }
        },
        state={"messages": messages},
    )

    result = await _run_internal_document_search(
        query="Current question",
        runtime=runtime,
        retriever=retriever,
    )

    assert "Insufficient evidence" in result

    assert retriever.calls == [
        {
            "query": "standalone retrieval query",
            "k": 5,
            "score_threshold": None,
            "user_id": "tenant-a",
        }
    ]

    assert contextualizer.question == "Current question"
    assert [
        message.content
        for message in contextualizer.history
    ] == [
        "Previous question",
        "Previous answer",
    ]


@pytest.mark.asyncio
async def test_internal_search_rejects_missing_user_context():
    """Fail closed when ToolRuntime config lacks an authenticated user_id."""
    retriever = FakeRetriever()

    runtime = SimpleNamespace(
        config={"configurable": {}},
        state={"messages": []},
    )

    result = await _run_internal_document_search(
        query="Private document question",
        runtime=runtime,
        retriever=retriever,
    )

    assert "authenticated user context" in result
    assert retriever.calls == []


@pytest.mark.asyncio
async def test_call_model_preserves_config_during_local_fallback():
    """Ensure RunnableConfig is passed intact to both primary and fallback models."""
    primary = _FakeToolBoundModel(
        exc=RuntimeError("Simulated primary model failure")
    )
    fallback = _FakeToolBoundModel(
        response=AIMessage(content="Fallback answer")
    )

    router = ModelRouter(
        app_settings=_make_router_settings(),
        retry_backoff_seconds=0.0,
    )
    router.register_provider("gemini", lambda _candidate: primary)
    router.register_provider("ollama", lambda _candidate: fallback)

    agent = RAGGraph(retriever=FakeRetriever())
    agent.store = None
    # Bypass the APP_ENV=test lambda so call_model exercises ModelRouter.
    agent.model_with_tools = None
    agent.model_router = router

    config = {
        "configurable": {
            "thread_id": "fallback-test-thread",
            "user_id": "fallback-test-user",
        }
    }

    result = await agent.call_model(
        {
            "messages": [
                HumanMessage(content="Test question"),
            ]
        },
        config,
    )

    assert primary.received_configs
    assert all(cfg == config for cfg in primary.received_configs)
    assert fallback.received_configs == [config]
    assert result["messages"][-1].content == "Fallback answer"


@pytest.mark.asyncio
async def test_call_model_locks_to_local_ollama_when_private_source_present():
    """Never invoke cloud models once private document evidence enters chat state."""
    cloud = _FakeToolBoundModel(
        response=AIMessage(content="Cloud must not run")
    )
    local = _FakeToolBoundModel(
        response=AIMessage(content="Local private answer")
    )

    router = ModelRouter(
        app_settings=_make_router_settings(),
        retry_backoff_seconds=0.0,
    )
    router.register_provider("gemini", lambda _candidate: cloud)
    router.register_provider("ollama", lambda _candidate: local)

    agent = RAGGraph(retriever=FakeRetriever())
    agent.store = None
    agent.model_with_tools = None
    agent.model_router = router

    private_sources = json.dumps(
        [{"source": "secret.pdf", "visibility": "private", "score": 0.9}]
    )
    tool_msg = ToolMessage(
        content=f"ANSWER:\nConfidential fact.\n\n--- INTERNAL SOURCES DATA ---\n{private_sources}",
        tool_call_id="call-1",
        name="search_internal_documents",
    )

    config = {
        "configurable": {
            "thread_id": "private-thread",
            "user_id": "admin-user",
        }
    }

    result = await agent.call_model(
        {
            "messages": [
                HumanMessage(content="What is in my private doc?"),
                tool_msg,
            ]
        },
        config,
    )

    assert cloud.received_configs == []
    assert local.received_configs == [config]
    assert result["messages"][-1].content == "Local private answer"
