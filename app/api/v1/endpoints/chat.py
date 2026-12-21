
"""Authenticated chat endpoint with response provenance."""

import asyncio
import hashlib
import json
import logging
import uuid
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_mcp_adapters.client import MultiServerMCPClient

from app.dependencies import get_current_user
from app.models.schemas import ChatRequest, ChatResponse, ChatSource
from app.rag.rag_graph import RAGGraph, clean_answer
from app.services.guardrail_service import (
    InputGuardrail,
    SecurityViolationError,
)


router = APIRouter(prefix="/api/v1/chat", tags=["Chat Interface"])
logger = logging.getLogger(__name__)

SOURCE_MARKER = "--- INTERNAL SOURCES DATA ---"

_mcp_client: MultiServerMCPClient | None = None
_mcp_tools: list = []
_mcp_lock = asyncio.Lock()
_graph_lock = asyncio.Lock()


def _message_content_to_text(content: Any) -> str:
    """Convert supported message content blocks into plain text."""
    if isinstance(content, str):
        return content

    if isinstance(content, list):
        parts = []

        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                text_value = item.get("text")
                if isinstance(text_value, str):
                    parts.append(text_value)

        return "\n".join(parts)

    return ""


def _extract_internal_sources(
    tool_messages: list[ToolMessage],
) -> list[ChatSource]:
    """Extract validated source metadata from internal-search tool results."""
    sources: list[ChatSource] = []
    seen: set[tuple] = set()

    for message in tool_messages:
        if message.name != "search_internal_documents":
            continue

        content = _message_content_to_text(message.content)

        if SOURCE_MARKER not in content:
            continue

        raw_json = content.split(SOURCE_MARKER, 1)[1].strip()

        try:
            payload = json.loads(raw_json)
        except (json.JSONDecodeError, TypeError):
            logger.warning(
                "Internal-search tool returned invalid source metadata."
            )
            continue

        if not isinstance(payload, list):
            continue

        for item in payload:
            if not isinstance(item, dict):
                continue

            try:
                source = ChatSource.model_validate(item)
            except Exception:
                logger.warning(
                    "An internal source entry failed schema validation."
                )
                continue

            identity = (
                source.source,
                source.source_type,
                source.chunk_index,
                source.chunk_count,
            )

            if identity in seen:
                continue

            seen.add(identity)
            sources.append(source)

    return sources


def extract_chat_provenance(
    messages: list,
    turn_message_id: str,
) -> dict:
    """Report tool execution and retrieved sources for the current user turn."""
    turn_start_index = next(
        (
            index
            for index, message in enumerate(messages)
            if getattr(message, "id", None) == turn_message_id
        ),
        None,
    )

    if turn_start_index is None:
        logger.warning(
            "Could not locate the current user message in the graph result."
        )
        return {
            "internal_search_performed": False,
            "web_search_performed": False,
            "other_tools_performed": False,
            "internal_sources": [],
        }

    current_turn_messages = messages[turn_start_index + 1:]

    tool_messages = [
        message
        for message in current_turn_messages
        if isinstance(message, ToolMessage)
    ]

    executed_tool_names = {
        message.name
        for message in tool_messages
        if isinstance(message.name, str) and message.name
    }

    internal_search_performed = (
        "search_internal_documents" in executed_tool_names
    )
    current_datetime_tool_performed = (
    "get_current_datetime" in executed_tool_names
    )
    web_search_performed = "search_web" in executed_tool_names

    known_tools = {
        "search_internal_documents",
        "get_current_datetime",
        "search_web",
    }

    other_tools_performed = any(
        name not in known_tools
        for name in executed_tool_names
    )

    internal_sources = _extract_internal_sources(tool_messages)

    return {
        "internal_search_performed": internal_search_performed,
        "web_search_performed": web_search_performed,
        "other_tools_performed": other_tools_performed,
        "internal_sources": internal_sources,
        "current_datetime_tool_performed": current_datetime_tool_performed,
    }


async def get_mcp_tools() -> list:
    """Lazily initialize MCP tools exactly once."""
    global _mcp_client, _mcp_tools

    if _mcp_client is not None:
        return _mcp_tools

    async with _mcp_lock:
        if _mcp_client is not None:
            return _mcp_tools

        try:
            logger.info("Initializing MCP client.")

            _mcp_client = MultiServerMCPClient(
                {
                    "local_system": {
                        "command": "python",
                        "args": ["scripts/local_mcp_server.py"],
                        "transport": "stdio",
                    }
                }
            )

            _mcp_tools = await _mcp_client.get_tools()

            logger.info(
                "MCP tools initialized: %d",
                len(_mcp_tools),
            )

        except Exception as exc:
            logger.error(
                "MCP initialization failed (%s).",
                type(exc).__name__,
            )
            _mcp_client = None
            _mcp_tools = []

    return _mcp_tools


async def get_chat_agent(request: Request) -> RAGGraph:
    """Return the cached chat agent, creating it once."""
    cached = getattr(request.app.state, "chat_rag_graph", None)

    if cached is not None:
        return cached

    async with _graph_lock:
        cached = getattr(request.app.state, "chat_rag_graph", None)

        if cached is not None:
            return cached

        base: RAGGraph = request.app.state.rag_graph
        mcp_tools = await get_mcp_tools()

        agent = RAGGraph(
            mcp_tools=mcp_tools,
            store=base.store,
            checkpointer=base.checkpointer,
            retriever=base.retriever,
        )

        request.app.state.chat_rag_graph = agent

        logger.info("Chat RAGGraph cached in app.state.")

        return agent


@router.post("/", response_model=ChatResponse)
async def chat_with_agent(
    request: ChatRequest,
    fastapi_req: Request,
    user_id: str = Depends(get_current_user),
) -> ChatResponse:
    """Validate, execute, and return a chat response with provenance."""
    request_id = uuid.uuid4().hex

    logger.info("Chat start: request_id=%s", request_id)

    guardrail = InputGuardrail()

    try:
        await guardrail.verify_safe_content(request.query)
    except SecurityViolationError as exc:
        raise HTTPException(
            status_code=400,
            detail=exc.message,
        ) from exc

    try:
        agent = await get_chat_agent(fastapi_req)

        raw_identity = (
            f"{user_id}::{request.user_id}"
        ).encode("utf-8")

        secure_thread_id = hashlib.sha256(
            raw_identity
        ).hexdigest()

        config = {
            "configurable": {
                "thread_id": secure_thread_id,
                "user_id": user_id,
            }
        }

        user_message = HumanMessage(
            content=request.query,
            id=request_id,
        )

        result = await agent.graph.ainvoke(
            {"messages": [user_message]},
            config=config,
        )

        final = (
            clean_answer(result["messages"][-1].content)
            or "I couldn't generate a response."
        )

        provenance = extract_chat_provenance(
            messages=result["messages"],
            turn_message_id=request_id,
        )

        logger.info(
            (
                "Chat end: request_id=%s answer_length=%d "
                "internal_search=%s web_search=%s other_tools=%s "
                "source_count=%d"
            ),
            request_id,
            len(final),
            provenance["internal_search_performed"],
            provenance["web_search_performed"],
            provenance["other_tools_performed"],
            len(provenance["internal_sources"]),
        )

        return ChatResponse(
            answer=final,
            **provenance,
        )

    except HTTPException:
        raise

    except Exception as exc:
        logger.exception(
            "Chat failed: request_id=%s error_type=%s",
            request_id,
            type(exc).__name__,
        )

        raise HTTPException(
            status_code=500,
            detail=f"Internal error (request {request_id}).",
        ) from exc
