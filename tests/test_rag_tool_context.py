
from types import SimpleNamespace

import pytest

from langchain_core.messages import AIMessage, HumanMessage

import app.rag.rag_graph as rag_graph_module
import app.rag.tools as rag_tools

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
        self.question = question
        self.history = history
        return "standalone retrieval query"


def test_prior_history_excludes_current_user_message():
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
    tool = create_internal_document_search_tool(FakeRetriever())

    assert set(tool.args) == {"query"}


@pytest.mark.asyncio
async def test_internal_search_uses_authenticated_tenant_and_history(
    monkeypatch,
):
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
async def test_call_model_preserves_config_during_local_fallback(
    monkeypatch,
):
    class PrimaryModel:
        def __init__(self):
            self.received_config = None

        async def ainvoke(self, messages, config=None):
            self.received_config = config
            raise RuntimeError("Simulated primary model failure")

    class FallbackRunnable:
        def __init__(self):
            self.received_config = None

        async def ainvoke(self, messages, config=None):
            self.received_config = config
            return AIMessage(content="Fallback answer")

    fallback = FallbackRunnable()

    class FakeChatOllama:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def bind_tools(self, tools):
            return fallback

    monkeypatch.setattr(
        rag_graph_module,
        "ChatOllama",
        FakeChatOllama,
    )

    agent = RAGGraph(
        retriever=FakeRetriever(),
    )

    agent.store = None

    primary = PrimaryModel()
    agent.model_with_tools = primary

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

    assert primary.received_config == config
    assert fallback.received_config == config
    assert result["messages"][-1].content == "Fallback answer"
