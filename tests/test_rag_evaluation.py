"""Offline unit tests for Phase 6 RAG evaluation harness and RAG latency optimizations."""

import importlib.util
import logging
from pathlib import Path
from types import SimpleNamespace

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage
import pytest

import app.rag.tools as rag_tools
from app.models.schemas import ChatSource
from app.rag.evidence_sufficiency import EvidenceAssessment
from app.rag.tools import (
    _filter_relevant_results,
    _run_internal_document_search,
)


def _load_eval_module():
    """Load scripts/evaluate_rag_quality.py by explicit file path.

    Avoids sys.path collisions with any third-party `scripts` package installed
    in the active Python environment.
    """
    script_path = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "evaluate_rag_quality.py"
    )
    spec = importlib.util.spec_from_file_location(
        "evaluate_rag_quality_module",
        script_path,
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


eval_mod = _load_eval_module()


def test_normalize_eval_text_handles_persian_digits_and_arabic_variants():
    """Persian/Arabic digits and Arabic ي/ك must normalize consistently."""
    assert eval_mod.normalize_eval_text("مدت نگهداری ۳۰ روز و كد ۷۴۲ است") == (
        "مدت نگهداری 30 روز و کد 742 است"
    )
    assert eval_mod.normalize_eval_text("Horizon-9   OCTOBER 15") == (
        "horizon-9 october 15"
    )


def test_evaluation_suite_covers_shared_private_bilingual_and_tools():
    """Ensure the repeatable suite includes shared, private, fa, en, and tool cases."""
    corpus = eval_mod.build_evaluation_corpus()
    cases = eval_mod.build_evaluation_cases()

    visibilities = {doc.visibility for doc in corpus}
    languages = {doc.source_language for doc in corpus}

    assert visibilities == {"shared", "private"}
    assert languages == {"fa", "en"}
    assert len(cases) == 10
    assert any(c.require_local_private_synthesis for c in cases)
    assert any(c.expect_datetime_tool is True for c in cases)
    assert any(c.setup_turns for c in cases)


def test_score_case_detects_private_leakage_and_cloud_privacy_violation():
    """Evaluator must fail when private terms leak or private synthesis uses cloud."""
    isolation_case = eval_mod.EvaluationCase(
        case_id="leak_check",
        description="User B must not see private secret",
        user_id="eval_user_b",
        query="What is the secret?",
        must_not_contain=("742",),
        must_exclude_sources=("private_admin_memo_fa.txt",),
        expect_internal_search=True,
    )

    leaked = eval_mod.score_case_result(
        isolation_case,
        answer="کد محرمانه ۷۴۲ است.",
        provenance={
            "internal_search_performed": True,
            "web_search_performed": False,
            "current_datetime_tool_performed": False,
            "internal_sources": [
                ChatSource(source="private_admin_memo_fa.txt", score=0.91)
            ],
        },
        telemetry_events=[],
        latency_seconds=1.2,
    )
    assert leaked.passed is False
    assert "leaked_forbidden_term:742" in leaked.failure_reasons
    assert (
        "leaked_excluded_source:private_admin_memo_fa.txt"
        in leaked.failure_reasons
    )

    private_local_case = eval_mod.EvaluationCase(
        case_id="local_check",
        description="Admin private synthesis must stay local",
        user_id="eval_admin",
        query="Secret?",
        must_contain_groups=(("742",),),
        expect_internal_search=True,
        must_include_source="private_admin_memo_fa.txt",
        require_local_private_synthesis=True,
    )

    cloud_violation = eval_mod.score_case_result(
        private_local_case,
        answer="کد ۷۴۲ است.",
        provenance={
            "internal_search_performed": True,
            "web_search_performed": False,
            "current_datetime_tool_performed": False,
            "internal_sources": [
                ChatSource(source="private_admin_memo_fa.txt", score=0.88)
            ],
        },
        telemetry_events=[
            {
                "task": "rag_answer",
                "provider": "gemini",
                "model": "x",
                "is_cloud": True,
            },
        ],
        latency_seconds=1.5,
    )
    assert cloud_violation.passed is False
    assert (
        "privacy_violation:rag_answer_used_cloud"
        in cloud_violation.failure_reasons
    )


def test_router_telemetry_collector_parses_structured_events():
    """Collector should parse ModelRouter JSON payloads and ignore unrelated logs."""
    collector = eval_mod.RouterTelemetryCollector()
    test_logger = logging.getLogger("test.router.telemetry")
    test_logger.setLevel(logging.INFO)
    test_logger.addHandler(collector)
    try:
        test_logger.info("Unrelated message")
        test_logger.info(
            'ModelRouter succeeded: {"task": "rag_answer", "provider": "ollama", '
            '"model": "llama3.1", "is_cloud": false}'
        )
    finally:
        test_logger.removeHandler(collector)

    assert len(collector.events) == 1
    assert collector.events[0]["provider"] == "ollama"
    assert collector.events[0]["is_cloud"] is False


def test_filter_relevant_results_drops_tail_noise_but_keeps_persian_low_scores():
    """Drop obvious unrelated tail chunks when top_score>=0.60, keep moderate hits."""
    doc_a = Document(page_content="Strong hit", metadata={"source": "a.txt"})
    doc_b = Document(page_content="Unrelated", metadata={"source": "b.txt"})

    # Strong hit (0.84) + unrelated tail (0.41) -> keep only a.txt.
    filtered_strong = _filter_relevant_results([(doc_a, 0.8393), (doc_b, 0.4119)])
    assert [doc.metadata["source"] for doc, _ in filtered_strong] == ["a.txt"]

    # Lower-scoring Persian match (0.44) + second doc (0.39) -> keep both.
    filtered_persian = _filter_relevant_results([(doc_a, 0.441), (doc_b, 0.392)])
    assert [doc.metadata["source"] for doc, _ in filtered_persian] == [
        "a.txt",
        "b.txt",
    ]


@pytest.mark.asyncio
async def test_internal_search_skips_contextualizer_when_history_empty_and_skips_duplicate_eval(
    monkeypatch: pytest.MonkeyPatch,
):
    """First-turn RAG skips QueryContextualizer and skips re-evaluating duplicate chunks."""
    shared_doc = Document(
        page_content="Unrelated policy content.",
        metadata={
            "source_id": "src-1",
            "source": "policy.txt",
            "visibility": "shared",
            "chunk_index": 1,
        },
    )

    class StaticRetriever:
        def __init__(self):
            self.queries = []

        async def retrieve(self, query, k=4, score_threshold=None, user_id=None):
            self.queries.append(query)
            # Both initial and alternative queries return the exact same chunk.
            return [(shared_doc, 0.41)]

    contextualizer_calls = []

    class FailIfCalledContextualizer:
        async def contextualize(self, question, history=None):
            contextualizer_calls.append(question)
            return question

    eval_calls = []

    class InsufficientEvaluator:
        async def evaluate(self, question, results):
            eval_calls.append(question)
            return EvidenceAssessment(sufficient=False, reason="Not in docs")

    class AltPlanner:
        async def create_alternative_query(self, question, attempted_query):
            return "alternative rewritten query"

    monkeypatch.setattr(
        rag_tools, "QueryContextualizer", lambda: FailIfCalledContextualizer()
    )
    monkeypatch.setattr(
        rag_tools, "EvidenceSufficiencyEvaluator", lambda: InsufficientEvaluator()
    )
    monkeypatch.setattr(rag_tools, "ResearchQueryPlanner", lambda: AltPlanner())
    monkeypatch.setattr(rag_tools, "RAGChain", lambda retriever: object())

    retriever = StaticRetriever()
    runtime = SimpleNamespace(
        config={"configurable": {"user_id": "user-b", "k": 4}},
        state={"messages": [HumanMessage(content="Standalone question")]},
    )

    output = await _run_internal_document_search(
        query="Standalone question",
        runtime=runtime,
        retriever=retriever,
    )

    assert "Insufficient evidence" in output
    # No prior history -> QueryContextualizer skipped completely.
    assert contextualizer_calls == []
    assert retriever.queries == ["Standalone question", "alternative rewritten query"]
    # Alternative retrieval returned identical chunk -> second evaluator call skipped.
    assert len(eval_calls) == 1
