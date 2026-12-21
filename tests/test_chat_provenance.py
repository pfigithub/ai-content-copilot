
import json

from langchain_core.messages import HumanMessage, ToolMessage

from app.api.v1.endpoints.chat import extract_chat_provenance


SOURCE_MARKER = "--- INTERNAL SOURCES DATA ---"


def test_internal_search_provenance_includes_valid_sources():
    """Extract internal source metadata from the current turn."""
    sources = [
        {
            "source": "research.pdf",
            "source_type": "pdf",
            "chunk_index": 2,
            "chunk_count": 8,
            "score": 0.87,
        }
    ]

    messages = [
        HumanMessage(
            content="Find the information in my documents.",
            id="current-turn",
        ),
        ToolMessage(
            content=(
                "ANSWER:\nRelevant information.\n\n"
                f"{SOURCE_MARKER}\n"
                f"{json.dumps(sources)}"
            ),
            tool_call_id="call-1",
            name="search_internal_documents",
        ),
    ]

    result = extract_chat_provenance(
        messages=messages,
        turn_message_id="current-turn",
    )

    assert result["internal_search_performed"] is True
    assert result["web_search_performed"] is False
    assert result["other_tools_performed"] is False

    assert len(result["internal_sources"]) == 1
    assert result["internal_sources"][0].source == "research.pdf"
    assert result["internal_sources"][0].chunk_index == 2


def test_previous_turn_tools_are_not_attributed_to_current_turn():
    """Do not report tool calls made before the current user message."""
    messages = [
        HumanMessage(content="Previous question", id="previous-turn"),
        ToolMessage(
            content="Previous search result",
            tool_call_id="old-call",
            name="search_internal_documents",
        ),
        HumanMessage(content="Current question", id="current-turn"),
    ]

    result = extract_chat_provenance(
        messages=messages,
        turn_message_id="current-turn",
    )

    assert result["internal_search_performed"] is False
    assert result["web_search_performed"] is False
    assert result["other_tools_performed"] is False
    assert result["internal_sources"] == []


def test_web_search_is_reported_without_internal_sources():
    """Identify web search independently from document retrieval."""
    messages = [
        HumanMessage(content="Find recent information.", id="current-turn"),
        ToolMessage(
            content="Web search result",
            tool_call_id="call-2",
            name="search_web",
        ),
    ]

    result = extract_chat_provenance(
        messages=messages,
        turn_message_id="current-turn",
    )

    assert result["internal_search_performed"] is False
    assert result["web_search_performed"] is True
    assert result["internal_sources"] == []


def test_other_tools_are_reported_without_exposing_tool_names():
    """Detect connected tools without returning their internal names."""
    messages = [
        HumanMessage(content="Use a connected tool.", id="current-turn"),
        ToolMessage(
            content="Tool result",
            tool_call_id="call-3",
            name="local_system_example",
        ),
    ]

    result = extract_chat_provenance(
        messages=messages,
        turn_message_id="current-turn",
    )

    assert result["other_tools_performed"] is True


def test_invalid_source_json_does_not_break_chat_provenance():
    """Ignore malformed source metadata while preserving execution status."""
    messages = [
        HumanMessage(content="Search my documents.", id="current-turn"),
        ToolMessage(
            content=f"ANSWER:\nResult\n{SOURCE_MARKER}\n{{invalid-json",
            tool_call_id="call-4",
            name="search_internal_documents",
        ),
    ]

    result = extract_chat_provenance(
        messages=messages,
        turn_message_id="current-turn",
    )

    assert result["internal_search_performed"] is True
    assert result["internal_sources"] == []


def test_missing_turn_id_does_not_attribute_historical_tools():
    """Return empty provenance if the current turn cannot be identified."""
    messages = [
        ToolMessage(
            content="Old result",
            tool_call_id="call-5",
            name="search_internal_documents",
        )
    ]

    result = extract_chat_provenance(
        messages=messages,
        turn_message_id="missing-turn",
    )

    assert result["internal_search_performed"] is False
    assert result["internal_sources"] == []
