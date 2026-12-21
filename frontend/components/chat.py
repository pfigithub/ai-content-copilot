
"""Chat interface with persistent history and answer provenance."""

import logging
from uuid import uuid4

import streamlit as st

from frontend.api_client import post
from frontend.config import CHAT_URL


logger = logging.getLogger(__name__)

CHAT_TIMEOUT = (10, 300)
MAX_CHAT_MESSAGE_LENGTH = 1000


def _get_error_detail(response) -> str | None:
    """Extract a safe, user-facing detail from an API error response."""
    try:
        payload = response.json()
    except (ValueError, AttributeError):
        return None

    if not isinstance(payload, dict):
        return None

    detail = payload.get("detail")

    return (
        detail.strip()
        if isinstance(detail, str) and detail.strip()
        else None
    )


def _get_http_error_message(response) -> str:
    """Map API failures to messages that do not expose internal details."""
    status_code = response.status_code

    if status_code == 0:
        return (
            "I couldn't connect to the AI service. "
            "Check that the API is running and try again."
        )

    if status_code == 400:
        detail = _get_error_detail(response)
        if detail:
            return f"Your message was rejected: {detail}"
        return "Your message was rejected by the security or validation checks."

    if status_code == 403:
        return "You do not currently have permission to perform this request."

    if status_code == 422:
        return "The request could not be validated. Please review your message."

    if status_code == 429:
        return "The service is receiving too many requests. Please try again shortly."

    if status_code in (502, 503, 504):
        return (
            "A required AI service is temporarily unavailable or did not "
            "respond in time. Please try again."
        )

    if status_code >= 500:
        return (
            "The server encountered an internal error while processing "
            "your message. Please try again."
        )

    return f"The request failed with HTTP status {status_code}."


def _normalize_provenance(payload: dict) -> dict:
    """Validate provenance fields before storing them in session state."""
    raw_sources = payload.get("internal_sources", [])

    sources = [
        source
        for source in raw_sources
        if isinstance(source, dict)
    ] if isinstance(raw_sources, list) else []

    return {
        "internal_search_performed": bool(
            payload.get("internal_search_performed", False)
        ),
        "web_search_performed": bool(
            payload.get("web_search_performed", False)
        ),
        "other_tools_performed": bool(
            payload.get("other_tools_performed", False)
        ),
        "internal_sources": sources,
        "current_datetime_tool_performed": bool(
            payload.get("current_datetime_tool_performed", False)
        ),
    }


def _request_answer(prompt: str) -> tuple[str, bool, dict]:
    """Send a chat message and return its answer, error state, and provenance."""
    try:
        response = post(
            CHAT_URL,
            json={
                "query": prompt,
                "user_id": st.session_state.get("session_id") or "default",
            },
            timeout=CHAT_TIMEOUT,
        )

    except Exception:
        logger.exception("An unexpected error occurred during the chat request.")
        return (
            "An unexpected error prevented the assistant from completing "
            "your request. Please try again.",
            True,
            {},
        )

    if not response.ok:
        logger.warning(
            "Chat API returned HTTP status %s.",
            response.status_code,
        )
        return _get_http_error_message(response), True, {}

    try:
        payload = response.json()
    except ValueError:
        logger.warning("Chat API returned an invalid JSON response.")
        return "The server returned an unreadable response. Please try again.", True, {}

    if not isinstance(payload, dict):
        logger.warning("Chat API returned an unexpected response structure.")
        return "The server returned an unexpected response. Please try again.", True, {}

    answer = payload.get("answer")

    if not isinstance(answer, str) or not answer.strip():
        logger.warning("Chat API returned an empty or invalid answer.")
        return "The assistant returned an empty response. Please try again.", True, {}

    provenance = _normalize_provenance(payload)

    return answer.strip(), False, provenance


def _append_message(
    role: str,
    content: str,
    *,
    is_error: bool = False,
    provenance: dict | None = None,
) -> None:
    """Append a uniquely identified message to the active conversation."""
    message = {
        "id": uuid4().hex,
        "role": role,
        "content": content,
        "is_error": is_error,
    }

    if provenance:
        message.update(provenance)

    st.session_state.messages.append(message)


def _render_provenance(message: dict) -> None:
    """Render the tools used and internal sources returned for one answer."""
    internal_used = message.get("internal_search_performed", False)
    web_used = message.get("web_search_performed", False)
    other_used = message.get("other_tools_performed", False)
    sources = message.get("internal_sources", [])

    if message.get("current_datetime_tool_performed"):
        st.caption(
        "🕒 Current date and time retrieved from the configured application timezone."
    )

    if not any((internal_used, web_used, other_used)):
        st.caption(
            "Direct model response. No document or web search "
            "was executed during this turn. No external source "
            "verification was performed."
        )
        return

    if internal_used:
        if sources:
            with st.expander(
                f"📚 Internal sources ({len(sources)})",
                expanded=False,
            ):
                for index, source in enumerate(sources, start=1):
                    source_name = source.get("source") or "Unknown source"

                    st.text(f"{index}. {source_name}")

                    chunk_index = source.get("chunk_index")
                    chunk_count = source.get("chunk_count")
                    score = source.get("score")

                    details = []

                    if chunk_index is not None:
                        details.append(f"Chunk {chunk_index}")

                    if chunk_count is not None:
                        details.append(f"of {chunk_count}")

                    if isinstance(score, (int, float)):
                        details.append(f"Score: {score:.3f}")

                    if details:
                        st.caption(" · ".join(details))

        else:
            st.caption(
                "Internal document search was executed, but no source "
                "metadata was returned for this answer."
            )

    if web_used:
        st.caption(
            "🌐 Web search was executed. Result URLs are not yet exposed "
            "in the chat response."
        )

    if other_used:
        st.caption("Connected tools were also executed during this turn.")


def _render_history(messages: list[dict]) -> None:
    """Render all previously stored messages in conversation order."""
    for message in messages:
        role = message.get("role")
        content = message.get("content", "")

        if role not in ("user", "assistant"):
            continue

        with st.chat_message(role):
            if message.get("is_error"):
                st.error(content)
            else:
                st.markdown(content)

            if role == "assistant" and not message.get("is_error"):
                _render_provenance(message)


def _send_message(prompt: str) -> None:
    """Display a new user message and render the assistant response."""
    cleaned_prompt = prompt.strip()

    if not cleaned_prompt:
        return

    _append_message("user", cleaned_prompt)

    with st.chat_message("user"):
        st.markdown(cleaned_prompt)
    
    # Append a placeholder FIRST so the answer is persisted no matter
    # what happens to the spinner / context managers below.
    placeholder_id = uuid4().hex
    st.session_state.messages.append({
        "id": placeholder_id,
        "role": "assistant",
        "content": "⏳ Thinking...",
        "is_error": False,
    })
    placeholder_index = len(st.session_state.messages) - 1

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            answer, is_error, provenance = _request_answer(cleaned_prompt)

        if is_error:
            st.error(answer)
        else:
            st.markdown(answer)
            _render_provenance(provenance)

    st.session_state.messages[placeholder_index].update({
        "content": answer,
        "is_error": is_error,
        **(provenance or {}),
    })


def render() -> None:
    """Render the conversation history and accept a new user message."""
    st.markdown("#### 💬 Smart Chat")
    st.caption(
        "Ask questions about your indexed documents, current information, "
        "or general knowledge."
    )

    if not isinstance(st.session_state.get("messages"), list):
        st.session_state.messages = []

    _render_history(st.session_state.messages)

    prompt = st.chat_input(
        "Ask anything...",
        max_chars=MAX_CHAT_MESSAGE_LENGTH,
        key="chat_prompt",
    )

    if prompt is not None:
        _send_message(prompt)
