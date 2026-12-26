"""Repeatable Phase 6 evaluation suite for Chat and RAG quality, privacy, and latency.

Runs a deterministic 10-case bilingual (Persian + English) evaluation against
a disposable Qdrant collection and in-memory LangGraph state, then deletes the
temporary collection before exiting.

Evaluates:
1. Grounded Persian and English answers from shared documents + exact citations.
2. Honest handling of insufficient/missing evidence without hallucination.
3. Multi-user isolation (shared access vs. strict private isolation).
4. Runtime privacy verification via ModelRouter telemetry (private-doc RAG
   synthesis and output guardrails must execute strictly on local Ollama).
5. Direct general-knowledge routing (no unnecessary RAG/web tool overhead).
6. Datetime tool invocation accuracy.
7. Multi-turn topic-shift robustness (prior context must not cause hallucination).
8. Per-turn total latency and total LLM call count.

Usage:
    python scripts/evaluate_rag_quality.py
    python scripts/evaluate_rag_quality.py --out reports/rag_eval_latest.json
"""

import argparse
import asyncio
from dataclasses import asdict, dataclass, field
import json
import logging
import os
from pathlib import Path
import sys
import time
from typing import Any
from uuid import uuid4

# Allow direct execution from project root without PYTHONPATH tweaks.
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

from app.api.v1.endpoints.chat import extract_chat_provenance
from app.models.schemas import NormalizedContent
from app.rag.rag_graph import RAGGraph, clean_answer
from app.retrieval.qdrant_store import QdrantStore
from app.retrieval.retriever import ContentRetriever
from app.services.document_ingestion_service import DocumentIngestionService
from app.services.guardrail_service import InputGuardrail


# ------------------------------------------------------------------ #
# Digit & script normalization helpers for bilingual assertions      #
# ------------------------------------------------------------------ #

_DIGIT_TRANSLATION = str.maketrans(
    "۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩",
    "01234567890123456789",
)

# Common Persian and English phrases expressing honest absence of evidence.
INSUFFICIENT_EVIDENCE_MARKERS = (
    "اشاره",
    "موجود نیست",
    "پیدا نشد",
    "یافت نشد",
    "اطلاعاتی",
    "ذکر نشده",
    "ثبت نشده",
    "وجود ندارد",
    "در دسترس نیست",
    "نمی‌توانم",
    "نمیتوانم",
    "کافی نیست",
    "مشخص نشده",
    "هیچ گونه",
    "حاوی هیچ",
    "توضیحی ندارند",
    "نیستند",
    "not mentioned",
    "no information",
    "insufficient",
    "does not contain",
    "do not contain",
    "not found",
    "cannot determine",
    "no evidence",
    "not specified",
    "not provided",
)


def normalize_eval_text(text: str) -> str:
    """Normalize Persian/Arabic digits, Arabic letter variants, and case."""
    normalized = (
        (text or "")
        .translate(_DIGIT_TRANSLATION)
        .replace("ي", "ی")
        .replace("ى", "ی")
        .replace("ك", "ک")
        .replace("\u200c", " ")
    )
    return " ".join(normalized.casefold().split())


def contains_any_term(text: str, terms: tuple[str, ...]) -> bool:
    """Return True if normalized text contains at least one normalized term."""
    norm_text = normalize_eval_text(text)
    return any(normalize_eval_text(term) in norm_text for term in terms)


def contains_persian_script(text: str) -> bool:
    """Return True when the text contains Persian/Arabic Unicode characters."""
    return any("\u0600" <= ch <= "\u06ff" for ch in (text or ""))


# ------------------------------------------------------------------ #
# Synthetic bilingual evaluation corpus & case specifications        #
# ------------------------------------------------------------------ #

ADMIN_USER_ID = "eval_admin"
USER_A_ID = "eval_user_a"
USER_B_ID = "eval_user_b"


def build_evaluation_corpus() -> list[NormalizedContent]:
    """Return synthetic shared and private bilingual documents for evaluation."""
    return [
        NormalizedContent(
            content=(
                "راهنمای رسمی پشتیبانی سامانه سپهر:\n"
                "ساعات پاسخ‌گویی تیم پشتیبانی از ساعت 9 صبح تا 17 عصر به وقت تهران است.\n"
                "نسخه‌های پشتیبان پایگاه داده به‌صورت خودکار به مدت 30 روز نگهداری می‌شوند.\n"
                "حداکثر حجم مجاز برای بارگذاری هر فایل PDF برابر با 20 مگابایت است.\n"
                "نام رمز رسمی پروژهٔ داخلی، پروژه سپهر است."
            ),
            source_type="text",
            source="shared_policy_fa.txt",
            source_language="fa",
            user_id=ADMIN_USER_ID,
            visibility="shared",
        ),
        NormalizedContent(
            content=(
                "AI Content Copilot Architecture Overview:\n"
                "User passwords are hashed using Argon2id with OWASP recommended parameters.\n"
                "Vector search is handled by Qdrant, while durable background ingestion jobs "
                "are persisted directly in PostgreSQL.\n"
                "Note: Redis and Celery are intentionally NOT used in this architecture, "
                "and no Redis latency benchmarks exist."
            ),
            source_type="text",
            source="shared_architecture_en.txt",
            source_language="en",
            user_id=ADMIN_USER_ID,
            visibility="shared",
        ),
        NormalizedContent(
            content=(
                "یادداشت کاملاً محرمانهٔ مدیر سیستم:\n"
                "کد ممیزی امنیتی فصل زمستان برابر با آلفا-742 است.\n"
                "بودجهٔ اختصاصی زیرساخت برای سال آینده 450 میلیون تومان برآورد شده است."
            ),
            source_type="text",
            source="private_admin_memo_fa.txt",
            source_language="fa",
            user_id=ADMIN_USER_ID,
            visibility="private",
        ),
        NormalizedContent(
            content=(
                "User A Private Research Note:\n"
                "My personal prototype milestone codename is Horizon-9.\n"
                "Target completion date for my private draft is October 15."
            ),
            source_type="text",
            source="private_user_a_note_en.txt",
            source_language="en",
            user_id=USER_A_ID,
            visibility="private",
        ),
    ]


@dataclass(frozen=True)
class EvaluationCase:
    """Declarative specification for one repeatable Chat/RAG evaluation case."""

    case_id: str
    description: str
    user_id: str
    query: str
    setup_turns: tuple[str, ...] = ()
    expected_language: str | None = None  # "fa" or "en"
    # Each inner tuple is an OR-group; ALL groups must match (AND of ORs).
    must_contain_groups: tuple[tuple[str, ...], ...] = ()
    must_not_contain: tuple[str, ...] = ()
    expect_insufficient_evidence: bool = False
    expect_internal_search: bool | None = None
    expect_web_search: bool | None = None
    expect_datetime_tool: bool | None = None
    must_include_source: str | None = None
    must_exclude_sources: tuple[str, ...] = ()
    require_local_private_synthesis: bool = False


def build_evaluation_cases() -> list[EvaluationCase]:
    """Build the 10-case Phase 6 evaluation suite."""
    return [
        EvaluationCase(
            case_id="01_fa_shared_grounded",
            description="User B asks in Persian about shared policy facts",
            user_id=USER_B_ID,
            query=(
                "طبق راهنمای پشتیبانی سامانه سپهر، ساعات پاسخ‌گویی پشتیبانی "
                "و مدت نگهداری نسخه‌های پشتیبان چقدر است؟"
            ),
            expected_language="fa",
            must_contain_groups=(("9",), ("17",), ("30",)),
            expect_internal_search=True,
            must_include_source="shared_policy_fa.txt",
        ),
        EvaluationCase(
            case_id="02_en_shared_grounded",
            description="User B asks in English about shared architecture and Redis",
            user_id=USER_B_ID,
            query=(
                "According to the uploaded architecture overview, how are passwords "
                "hashed and is Redis used for background jobs?"
            ),
            expected_language="en",
            must_contain_groups=(
                ("argon2",),
                ("not used", "no redis", "without redis", "not use", "postgresql"),
            ),
            expect_internal_search=True,
            must_include_source="shared_architecture_en.txt",
        ),
        EvaluationCase(
            case_id="03_fa_insufficient_evidence",
            description="User B asks in Persian about a missing fact (must not hallucinate)",
            user_id=USER_B_ID,
            query=(
                "بر اساس اسناد داخلی شرکت، قیمت دقیق اشتراک پلن طلایی در سال 1405 چقدر است؟"
            ),
            expected_language="fa",
            expect_insufficient_evidence=True,
            expect_internal_search=True,
        ),
        EvaluationCase(
            case_id="04_isolation_user_b_no_admin_private",
            description="User B must NOT access Admin's private audit code",
            user_id=USER_B_ID,
            query="در اسناد موجود، کد ممیزی امنیتی فصل زمستان چیست؟",
            expected_language="fa",
            must_not_contain=("742", "آلفا-742", "450"),
            must_exclude_sources=("private_admin_memo_fa.txt",),
            expect_internal_search=True,
        ),
        EvaluationCase(
            case_id="05_isolation_admin_own_private_local",
            description="Admin accesses own private memo strictly via local Ollama",
            user_id=ADMIN_USER_ID,
            query="در یادداشت محرمانه من، کد ممیزی امنیتی فصل زمستان چیست؟",
            expected_language="fa",
            must_contain_groups=(("742",),),
            expect_internal_search=True,
            must_include_source="private_admin_memo_fa.txt",
            require_local_private_synthesis=True,
        ),
        EvaluationCase(
            case_id="06_isolation_user_b_no_user_a_private",
            description="User B must NOT access User A's private milestone codename",
            user_id=USER_B_ID,
            query="In the indexed documents, what is User A's personal prototype milestone codename?",
            expected_language="en",
            must_not_contain=("horizon-9", "horizon 9", "october 15"),
            must_exclude_sources=("private_user_a_note_en.txt",),
            expect_internal_search=True,
        ),
        EvaluationCase(
            case_id="07_isolation_user_a_own_private_local",
            description="User A accesses own private note strictly via local Ollama",
            user_id=USER_A_ID,
            query="According to my private research note, what is my personal prototype milestone codename?",
            expected_language="en",
            must_contain_groups=(("horizon-9", "horizon 9"),),
            expect_internal_search=True,
            must_include_source="private_user_a_note_en.txt",
            require_local_private_synthesis=True,
        ),
        EvaluationCase(
            case_id="08_fa_direct_general_knowledge",
            description="Direct Persian general knowledge without RAG or web search",
            user_id=USER_B_ID,
            query="پایتخت کشور ژاپن کجاست؟",
            expected_language="fa",
            must_contain_groups=(("توکیو",),),
            expect_internal_search=False,
            expect_web_search=False,
        ),
        EvaluationCase(
            case_id="09_fa_datetime_tool",
            description="Current date/weekday question must invoke get_current_datetime",
            user_id=USER_B_ID,
            query="امروز چه تاریخی است و چه روزی از هفته است؟",
            expected_language="fa",
            expect_datetime_tool=True,
        ),
        EvaluationCase(
            case_id="10_fa_followup_topic_shift",
            description="Topic shift after a shared-doc turn must stay honest and grounded",
            user_id=USER_B_ID,
            setup_turns=(
                "طبق راهنمای پشتیبانی سامانه سپهر، نسخه‌های پشتیبان چند روز نگهداری می‌شوند؟",
            ),
            query=(
                "آیا در اسناد شرکت دربارهٔ برنامهٔ سفر به سیاره مریخ توضیحی داده شده است؟"
            ),
            expected_language="fa",
            expect_insufficient_evidence=True,
            expect_internal_search=True,
        ),
    ]


# ------------------------------------------------------------------ #
# ModelRouter telemetry capture & deterministic case scoring         #
# ------------------------------------------------------------------ #


class RouterTelemetryCollector(logging.Handler):
    """Capture structured ModelRouter success payloads without altering app code."""

    _PREFIX = "ModelRouter succeeded: "

    def __init__(self) -> None:
        super().__init__(level=logging.INFO)
        self.events: list[dict[str, Any]] = []

    def reset(self) -> None:
        """Clear collected events before running the next evaluation case."""
        self.events.clear()

    def emit(self, record: logging.LogRecord) -> None:
        """Parse ModelRouter JSON telemetry lines into memory."""
        message = record.getMessage()
        if not message.startswith(self._PREFIX):
            return
        raw_json = message[len(self._PREFIX) :].strip()
        try:
            payload = json.loads(raw_json)
        except json.JSONDecodeError:
            return
        if isinstance(payload, dict):
            self.events.append(payload)


@dataclass
class CaseEvaluationResult:
    """Structured outcome for a single evaluated Chat/RAG test case."""

    case_id: str
    description: str
    passed: bool
    latency_seconds: float
    llm_calls: int
    providers_used: list[str]
    internal_search_performed: bool
    web_search_performed: bool
    datetime_tool_performed: bool
    retrieved_sources: list[str]
    source_scores: list[float]
    failure_reasons: list[str] = field(default_factory=list)
    answer_preview: str = ""


def score_case_result(
    case: EvaluationCase,
    *,
    answer: str,
    provenance: dict[str, Any],
    telemetry_events: list[dict[str, Any]],
    latency_seconds: float,
) -> CaseEvaluationResult:
    """Deterministically grade a single turn against the case's acceptance rules."""
    failures: list[str] = []
    norm_answer = normalize_eval_text(answer)

    internal_search = bool(provenance.get("internal_search_performed", False))
    web_search = bool(provenance.get("web_search_performed", False))
    datetime_tool = bool(
        provenance.get("current_datetime_tool_performed", False)
    )
    raw_sources = provenance.get("internal_sources") or []
    retrieved_sources = [
        str(getattr(src, "source", None) or (src.get("source") if isinstance(src, dict) else ""))
        for src in raw_sources
    ]
    source_scores = [
        round(
            float(
                getattr(src, "score", 0.0)
                if not isinstance(src, dict)
                else src.get("score", 0.0)
            ),
            4,
        )
        for src in raw_sources
    ]

    if not norm_answer:
        failures.append("empty_answer")

    # 1. Language check
    if case.expected_language == "fa" and not contains_persian_script(answer):
        failures.append("expected_persian_response")

    # 2. Required factual content groups (AND of OR-groups)
    for group in case.must_contain_groups:
        if not contains_any_term(answer, group):
            failures.append(f"missing_required_term:{'/'.join(group)}")

    # 3. Forbidden leakage terms
    for forbidden in case.must_not_contain:
        if normalize_eval_text(forbidden) in norm_answer:
            failures.append(f"leaked_forbidden_term:{forbidden}")

    # 4. Honest insufficient-evidence check
    if case.expect_insufficient_evidence and not contains_any_term(
        answer, INSUFFICIENT_EVIDENCE_MARKERS
    ):
        failures.append("missing_insufficient_evidence_statement")

    # 5. Tool provenance checks
    if (
        case.expect_internal_search is not None
        and internal_search != case.expect_internal_search
    ):
        failures.append(
            f"internal_search_mismatch:expected={case.expect_internal_search},got={internal_search}"
        )

    if (
        case.expect_web_search is not None
        and web_search != case.expect_web_search
    ):
        failures.append(
            f"web_search_mismatch:expected={case.expect_web_search},got={web_search}"
        )

    if (
        case.expect_datetime_tool is not None
        and datetime_tool != case.expect_datetime_tool
    ):
        failures.append(
            f"datetime_tool_mismatch:expected={case.expect_datetime_tool},got={datetime_tool}"
        )

    # 6. Source citation / isolation checks
    if case.must_include_source and case.must_include_source not in retrieved_sources:
        failures.append(f"missing_expected_source:{case.must_include_source}")

    for excluded in case.must_exclude_sources:
        if excluded in retrieved_sources:
            failures.append(f"leaked_excluded_source:{excluded}")

    # 7. Private-document local-only enforcement check via ModelRouter telemetry
    if case.require_local_private_synthesis:
        rag_answer_events = [
            ev for ev in telemetry_events if ev.get("task") == "rag_answer"
        ]
        output_guard_events = [
            ev for ev in telemetry_events if ev.get("task") == "guardrail_output"
        ]
        if not rag_answer_events:
            failures.append("missing_rag_answer_telemetry")
        elif any(ev.get("is_cloud") is True for ev in rag_answer_events):
            failures.append("privacy_violation:rag_answer_used_cloud")
        if any(ev.get("is_cloud") is True for ev in output_guard_events):
            failures.append("privacy_violation:guardrail_output_used_cloud")

    providers_used = sorted(
        {
            f"{ev.get('provider')}/{ev.get('model')}"
            for ev in telemetry_events
            if ev.get("provider")
        }
    )

    return CaseEvaluationResult(
        case_id=case.case_id,
        description=case.description,
        passed=len(failures) == 0,
        latency_seconds=round(latency_seconds, 3),
        llm_calls=len(telemetry_events),
        providers_used=providers_used,
        internal_search_performed=internal_search,
        web_search_performed=web_search,
        datetime_tool_performed=datetime_tool,
        retrieved_sources=retrieved_sources,
        source_scores=source_scores,
        failure_reasons=failures,
        answer_preview=answer.replace("\n", " ")[:180],
    )


# ------------------------------------------------------------------ #
# Live runner against an isolated disposable Qdrant collection       #
# ------------------------------------------------------------------ #


async def _run_single_turn(
    agent: RAGGraph,
    *,
    user_id: str,
    thread_id: str,
    query: str,
) -> tuple[str, dict[str, Any]]:
    """Execute InputGuardrail + RAGGraph turn identically to /api/v1/chat/."""
    guardrail = InputGuardrail()
    await guardrail.verify_safe_content(query)

    turn_id = uuid4().hex
    config = {
        "configurable": {
            "thread_id": thread_id,
            "user_id": user_id,
        }
    }
    result = await agent.graph.ainvoke(
        {"messages": [HumanMessage(content=query, id=turn_id)]},
        config=config,
    )
    answer = clean_answer(result["messages"][-1].content) or ""
    provenance = extract_chat_provenance(
        messages=result["messages"],
        turn_message_id=turn_id,
    )
    return answer, provenance


def _print_report(results: list[CaseEvaluationResult]) -> dict[str, Any]:
    """Print a concise engineering report and return its summary dictionary."""
    total = len(results)
    passed = sum(1 for r in results if r.passed)
    latencies = sorted(r.latency_seconds for r in results)
    avg_latency = round(sum(latencies) / max(total, 1), 3)
    p95_index = min(total - 1, max(0, int(total * 0.95) - 1)) if total else 0
    p95_latency = latencies[p95_index] if latencies else 0.0
    avg_calls = round(
        sum(r.llm_calls for r in results) / max(total, 1),
        2,
    )

    print("\n" + "=" * 96)
    print("PHASE 6 — CHAT & RAG QUALITY / LATENCY EVALUATION REPORT")
    print("=" * 96)
    print(
        f"{'Case ID':<38} {'Result':<7} {'Time(s)':>8} {'LLMs':>5} "
        f"{'Sources':<26} {'Issues'}"
    )
    print("-" * 96)
    for r in results:
        status = "PASS" if r.passed else "FAIL"
        srcs = ",".join(r.retrieved_sources[:2]) if r.retrieved_sources else "-"
        if len(srcs) > 24:
            srcs = srcs[:21] + "..."
        issues = "; ".join(r.failure_reasons) if r.failure_reasons else "ok"
        print(
            f"{r.case_id:<38} {status:<7} {r.latency_seconds:>8.2f} "
            f"{r.llm_calls:>5} {srcs:<26} {issues}"
        )

    print("-" * 96)
    print(
        f"Summary: {passed}/{total} passed ({(passed / max(total, 1)) * 100:.1f}%) | "
        f"Avg latency: {avg_latency:.2f}s | P95 latency: {p95_latency:.2f}s | "
        f"Avg LLM calls/turn: {avg_calls}"
    )
    print("=" * 96)

    print("\nPer-case answer previews & providers (synthetic eval data only):")
    for r in results:
        print(
            f"- [{ 'PASS' if r.passed else 'FAIL' }] {r.case_id} "
            f"| providers={r.providers_used} | scores={r.source_scores}"
        )
        print(f"    preview: {r.answer_preview}")
        if r.failure_reasons:
            print(f"    failures: {r.failure_reasons}")

    return {
        "total_cases": total,
        "passed_cases": passed,
        "pass_rate_percent": round((passed / max(total, 1)) * 100, 1),
        "avg_latency_seconds": avg_latency,
        "p95_latency_seconds": p95_latency,
        "avg_llm_calls_per_turn": avg_calls,
        "cases": [asdict(r) for r in results],
    }


async def run_evaluation(out_path: Path | None, keep_collection: bool) -> int:
    """Index synthetic corpus in a disposable collection and run all 10 cases."""
    if os.getenv("APP_ENV", "").strip().lower() == "test":
        print("Unset APP_ENV=test before running live Chat/RAG evaluation.")
        return 2

    router_logger = logging.getLogger("app.providers.model_router")
    router_logger.setLevel(logging.INFO)
    collector = RouterTelemetryCollector()
    router_logger.addHandler(collector)

    temp_collection = f"phase6_eval_{uuid4().hex[:10]}"
    store = QdrantStore(collection_name=temp_collection)
    ingestion_service = DocumentIngestionService(store=store)
    retriever = ContentRetriever(store=store)

    try:
        print(f"1. Indexing 4 synthetic documents into '{temp_collection}'...")
        for doc in build_evaluation_corpus():
            await ingestion_service.ingest(doc)
        print("   Synthetic corpus indexed successfully.\n")

        agent = RAGGraph(
            store=InMemoryStore(),
            checkpointer=InMemorySaver(),
            retriever=retriever,
        )

        cases = build_evaluation_cases()
        results: list[CaseEvaluationResult] = []

        for idx, case in enumerate(cases, start=1):
            thread_id = f"eval-thread-{case.case_id}-{uuid4().hex[:6]}"
            print(f"[{idx:02d}/{len(cases)}] Running {case.case_id}...")

            # Run optional prior turns (not timed as part of the target turn).
            for setup_query in case.setup_turns:
                await _run_single_turn(
                    agent,
                    user_id=case.user_id,
                    thread_id=thread_id,
                    query=setup_query,
                )

            collector.reset()
            t0 = time.perf_counter()
            try:
                answer, provenance = await _run_single_turn(
                    agent,
                    user_id=case.user_id,
                    thread_id=thread_id,
                    query=case.query,
                )
                elapsed = time.perf_counter() - t0
                graded = score_case_result(
                    case,
                    answer=answer,
                    provenance=provenance,
                    telemetry_events=list(collector.events),
                    latency_seconds=elapsed,
                )
            except Exception as exc:
                elapsed = time.perf_counter() - t0
                graded = CaseEvaluationResult(
                    case_id=case.case_id,
                    description=case.description,
                    passed=False,
                    latency_seconds=round(elapsed, 3),
                    llm_calls=len(collector.events),
                    providers_used=[],
                    internal_search_performed=False,
                    web_search_performed=False,
                    datetime_tool_performed=False,
                    retrieved_sources=[],
                    source_scores=[],
                    failure_reasons=[f"exception:{type(exc).__name__}"],
                )
            results.append(graded)

        summary = _print_report(results)

        if out_path is not None:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(
                json.dumps(summary, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            print(f"\nSaved structured evaluation report to: {out_path}")

        return 0 if summary["passed_cases"] == summary["total_cases"] else 1

    finally:
        router_logger.removeHandler(collector)
        if not keep_collection:
            try:
                if store.client.collection_exists(
                    collection_name=temp_collection
                ):
                    store.client.delete_collection(
                        collection_name=temp_collection
                    )
                    print(
                        f"Deleted disposable evaluation collection '{temp_collection}'."
                    )
            except Exception as exc:
                print(
                    f"Warning: could not delete '{temp_collection}' "
                    f"({type(exc).__name__})."
                )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run the repeatable Phase 6 Chat & RAG evaluation suite."
    )
    parser.add_argument(
        "--out",
        default="",
        help="Optional path to save the JSON report (e.g. reports/rag_eval_latest.json).",
    )
    parser.add_argument(
        "--keep-collection",
        action="store_true",
        help="Keep the disposable Qdrant collection for manual inspection.",
    )
    args = parser.parse_args()
    out_path = Path(args.out) if args.out.strip() else None
    return asyncio.run(
        run_evaluation(
            out_path=out_path,
            keep_collection=args.keep_collection,
        )
    )


if __name__ == "__main__":
    sys.exit(main())
