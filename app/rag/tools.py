"""Tools used by the document-aware chat agent."""

import asyncio
from collections.abc import Sequence
from datetime import datetime, timedelta
import json
import logging
from zoneinfo import ZoneInfo

from ddgs import DDGS
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.tools import BaseTool, tool
from langgraph.prebuilt import ToolRuntime

from app.config import settings
from app.providers.model_router import PrivacyScope, model_privacy_scope
from app.rag.evidence_sufficiency import EvidenceSufficiencyEvaluator
from app.rag.query_contextualizer import QueryContextualizer
from app.rag.rag_chain import RAGChain
from app.rag.research_query_planner import ResearchQueryPlanner
from app.retrieval.retriever import ContentRetriever


logger = logging.getLogger(__name__)

DOCUMENT_RETRIEVAL_TIMEOUT_SECONDS = 10.0
WEB_SEARCH_TIMEOUT_SECONDS = 10.0
DEFAULT_RETRIEVAL_K = 8
MAX_RETRIEVAL_K = 20


def _get_prior_conversation_history(
    messages: Sequence[BaseMessage],
) -> list[BaseMessage]:
    """Return conversational messages before the latest user message."""
    latest_user_index = next(
        (
            index
            for index in range(len(messages) - 1, -1, -1)
            if isinstance(messages[index], HumanMessage)
        ),
        None,
    )

    if latest_user_index is None:
        return []

    prior_messages = messages[:latest_user_index]

    return [
        message
        for message in prior_messages
        if isinstance(message, (HumanMessage, AIMessage))
        and not (
            isinstance(message, AIMessage)
            and message.tool_calls
        )
    ]


def _privacy_scope_for_results(
    results: Sequence[tuple[Document, float]],
) -> PrivacyScope:
    """Return 'private_local_only' if any retrieved document is not explicitly shared."""
    if any(
        document.metadata.get("visibility") != "shared"
        for document, _score in results
    ):
        return "private_local_only"
    return "public_or_shared"


async def _run_internal_document_search(
    query: str,
    runtime: ToolRuntime,
    retriever: ContentRetriever,
) -> str:
    """Run visibility-aware document retrieval using the current graph runtime."""
    if not query or not query.strip():
        return "The document search query cannot be empty."

    configurable = runtime.config.get("configurable") or {}
    user_id = configurable.get("user_id")

    if not isinstance(user_id, str) or not user_id.strip():
        logger.error(
            "Internal document search was rejected because user context is missing."
        )
        return (
            "Internal document search is unavailable because the "
            "authenticated user context is missing."
        )

    raw_k = configurable.get("k", DEFAULT_RETRIEVAL_K)
    if (
        isinstance(raw_k, bool)
        or not isinstance(raw_k, int)
        or raw_k < 1
    ):
        k = DEFAULT_RETRIEVAL_K
    else:
        k = min(raw_k, MAX_RETRIEVAL_K)

    raw_threshold = configurable.get("score_threshold")
    score_threshold = (
        float(raw_threshold)
        if isinstance(raw_threshold, (int, float))
        and not isinstance(raw_threshold, bool)
        else None
    )

    messages = runtime.state.get("messages", [])
    chat_history = _get_prior_conversation_history(messages)

    contextualizer = QueryContextualizer()

    try:
        standalone_query = await contextualizer.contextualize(
            question=query.strip(),
            history=chat_history,
        )
        standalone_query = standalone_query.strip() or query.strip()
    except Exception as exc:
        logger.warning(
            "Query contextualization failed (%s); using the original query.",
            type(exc).__name__,
        )
        standalone_query = query.strip()

    evaluator = EvidenceSufficiencyEvaluator()
    planner = ResearchQueryPlanner()
    rag_chain = RAGChain(retriever=retriever)

    async def retrieve(candidate_query: str):
        """Retrieve documents within the configured time limit."""
        return await asyncio.wait_for(
            retriever.retrieve(
                query=candidate_query,
                k=k,
                score_threshold=score_threshold,
                user_id=user_id,
            ),
            timeout=DOCUMENT_RETRIEVAL_TIMEOUT_SECONDS,
        )

    try:
        results = await retrieve(standalone_query)

        if not results:
            return (
                "Insufficient evidence found in the documents "
                "to definitively answer this question."
            )

        evidence_privacy = _privacy_scope_for_results(results)

        with model_privacy_scope(evidence_privacy):
            assessment = await evaluator.evaluate(
                question=standalone_query,
                results=results,
            )

            if not assessment.sufficient:
                logger.info(
                    "Initial evidence was insufficient; attempting alternative retrieval."
                )

                alternative_query = await planner.create_alternative_query(
                    question=standalone_query,
                    attempted_query=standalone_query,
                )

                if (
                    not alternative_query
                    or alternative_query.strip().casefold()
                    == standalone_query.casefold()
                ):
                    return (
                        "Insufficient evidence found in the documents "
                        "to definitively answer this question."
                    )

                alternative_results = await retrieve(alternative_query.strip())

                if not alternative_results:
                    return (
                        "Insufficient evidence found in the documents "
                        "to definitively answer this question."
                    )

                # Re-evaluate privacy scope on the alternative document set too.
                alt_privacy = _privacy_scope_for_results(alternative_results)
                with model_privacy_scope(alt_privacy):
                    alternative_assessment = await evaluator.evaluate(
                        question=standalone_query,
                        results=alternative_results,
                    )

                    if not alternative_assessment.sufficient:
                        return (
                            "Insufficient evidence found in the documents "
                            "to definitively answer this question."
                        )

                    results = alternative_results

        final_privacy = _privacy_scope_for_results(results)
        with model_privacy_scope(final_privacy):
            rag_response = await rag_chain.answer_from_results(
                query=standalone_query,
                results=results,
                history=chat_history,
            )

        sources_json = json.dumps(
            [
                source.model_dump()
                for source in rag_response.sources
            ],
            ensure_ascii=False,
        )

        return (
            f"ANSWER:\n{rag_response.answer}\n\n"
            f"--- INTERNAL SOURCES DATA ---\n{sources_json}"
        )

    except asyncio.TimeoutError:
        logger.warning("Internal document retrieval timed out.")
        return (
            "Document retrieval timed out. "
            "Please try the question again."
        )

    except Exception:
        logger.exception("Internal document search failed.")
        return (
            "The internal document search could not be completed. "
            "Please try again."
        )


def create_internal_document_search_tool(
    retriever: ContentRetriever,
) -> BaseTool:
    """Create a tenant-aware document-search tool using a shared retriever."""

    @tool
    async def search_internal_documents(
        query: str,
        runtime: ToolRuntime,
    ) -> str:
        """Search the user's indexed documents for specific facts and evidence."""
        return await _run_internal_document_search(
            query=query,
            runtime=runtime,
            retriever=retriever,
        )

    return search_internal_documents


def _search_web_sync(query: str) -> str:
    """Execute a synchronous web search with a bounded HTTP timeout."""

    with DDGS(timeout=10) as search:
        results = search.text(
            query=query,
            region="wt-wt",
            safesearch="moderate",
            max_results=5,
            backend="auto",
        )

    if not results:
        return "The web search returned no results."

    formatted_results = []

    for item in results:
        formatted_results.append(
            "\n".join(
                [
                    f"Title: {item.get('title', 'Unknown')}",
                    f"URL: {item.get('href', 'Unavailable')}",
                    f"Snippet: {item.get('body', '')}",
                ]
            )
        )

    return "\n\n".join(formatted_results)


@tool
async def search_web(query: str) -> str:
    """Search the web for current and time-sensitive information."""

    if not query or not query.strip():
        return "The web search query cannot be empty."

    try:
        return await asyncio.to_thread(
            _search_web_sync,
            query.strip(),
        )

    except Exception as exc:
        logger.warning(
            "Web search failed (%s).",
            type(exc).__name__,
        )
        return (
            "The web search is temporarily unavailable. "
            "Do not present time-sensitive information as verified."
        )


def _build_datetime_context(now: datetime) -> dict:
    """Build current and next-day local date information."""
    tomorrow_date = now.date() + timedelta(days=1)

    tomorrow = datetime.combine(
        tomorrow_date,
        now.timetz().replace(tzinfo=None),
        tzinfo=now.tzinfo,
    )

    return {
        "timezone": str(now.tzinfo),
        "current_datetime": now.isoformat(timespec="seconds"),
        "today_date": now.date().isoformat(),
        "today_weekday": now.strftime("%A"),
        "tomorrow_date": tomorrow.date().isoformat(),
        "tomorrow_weekday": tomorrow.strftime("%A"),
        "tomorrow_same_local_time": tomorrow.isoformat(
            timespec="seconds"
        ),
    }


@tool
def get_current_datetime() -> str:
    """Get the actual current date, time, weekday and tomorrow's local time.

    Use this tool whenever the user asks about current time,
    today's date, tomorrow, yesterday, weekdays or relative dates.
    """
    now = datetime.now(ZoneInfo(settings.app_timezone))

    return json.dumps(
        _build_datetime_context(now),
        ensure_ascii=False,
    )
