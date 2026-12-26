"""Pydantic request and response schemas for content, RAG, chat, and ingestion."""

from datetime import datetime
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    HttpUrl,
    field_validator,
    model_validator,
)

CategoryName = Literal[
    "technology", "economy", "politics", "science",
    "health", "culture", "sports", "media", "other",
]

TaskName = Literal["summarize", "analyze", "ideas"]

DocumentVisibility = Literal["shared", "private"]

IngestionJobStatus = Literal[
    "queued",
    "running",
    "completed",
    "failed",
    "cancelled",
]


class ContentRequest(BaseModel):
    """Validate content supplied for analysis or document ingestion."""

    model_config = ConfigDict(extra="forbid")

    text: str | None = Field(default=None, min_length=1, description="Text to analyze or index.")
    url: HttpUrl | None = Field(default=None, description="URL of the content to process.")
    source: str | None = Field(
        default=None, max_length=500,
        description="Optional source label for text input. URL inputs use the URL as their source."
    )
    task: TaskName | None = Field(default=None, description="Task to perform on the content.")
    instruction: str | None = Field(
        default=None, min_length=1,
        description="Optional user instruction that can refine the task and determine the response language."
    )

    @field_validator("text")
    @classmethod
    def validate_text(cls, value: str | None) -> str | None:
        if value is not None:
            value = value.strip()
            if not value:
                raise ValueError("Text cannot contain only whitespace.")
        return value

    @field_validator("instruction")
    @classmethod
    def validate_instruction(cls, value: str | None) -> str | None:
        if value is not None:
            value = value.strip()
            if not value:
                raise ValueError("Instruction cannot contain only whitespace.")
        return value

    @field_validator("source")
    @classmethod
    def validate_source_label(cls, value: str | None) -> str | None:
        if value is not None:
            value = value.strip()
            if not value:
                raise ValueError("Source cannot contain only whitespace.")
        return value

    @model_validator(mode="after")
    def validate_source(self) -> "ContentRequest":
        if self.text is None and self.url is None:
            raise ValueError("Either text or url must be provided.")
        if self.text is not None and self.url is not None:
            raise ValueError("Provide either text or url, not both.")
        if self.url is not None and self.source is not None:
            raise ValueError("A custom source label can only be provided with text.")
        return self


class DocumentIngestionRequest(ContentRequest):
    """Validate text or URL content submitted for knowledge-base ingestion.

    Defaults to 'private' (fail-safe) so documents are never accidentally
    exposed to all users if the caller omits visibility.
    """

    visibility: DocumentVisibility = Field(
        default="private",
        description="Access scope: 'shared' (all approved users) or 'private' (owner only).",
    )


class NormalizedContent(BaseModel):
    """Normalized internal representation passed through ingestion and analysis."""

    content: str
    source_type: Literal["text", "url", "pdf"]
    source: str | None = None
    task: TaskName | None = None
    instruction: str | None = None
    source_language: str | None = None
    pages: list[dict] | None = None
    user_id: str | None = None
    visibility: DocumentVisibility = "private"


class RAGQueryRequest(BaseModel):
    """Validate a question and its retrieval limit for the RAG API."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(
        min_length=1, max_length=8000,
        description="Question to answer using indexed content.",
    )
    k: int = Field(
        default=4, ge=1, le=10,
        description="Maximum number of relevant document chunks to retrieve.",
    )

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Question cannot contain only whitespace.")
        return value


class DocumentIngestionResponse(BaseModel):
    """Describe the result of storing content in the vector database."""

    source_type: Literal["text", "url", "pdf"]
    source: str | None = None
    visibility: DocumentVisibility = "private"
    chunks_created: int = Field(ge=1, description="Number of document chunks stored.")
    document_ids: list[str] = Field(min_length=1, description="IDs assigned to the stored document chunks.")


class IngestionJobResponse(BaseModel):
    """Public status snapshot of a durable background document ingestion job."""

    job_id: str
    source_type: Literal["text", "url", "pdf"]
    source: str | None = None
    visibility: DocumentVisibility
    status: IngestionJobStatus
    stage: str
    progress_current: int = Field(ge=0)
    progress_total: int = Field(ge=0)
    progress_percent: int = Field(ge=0, le=100)
    chunks_created: int | None = None
    error_message: str | None = None
    cancel_requested: bool = False
    can_retry: bool = False
    created_at: datetime
    started_at: datetime | None = None
    updated_at: datetime
    finished_at: datetime | None = None


class SummaryResult(BaseModel):
    title: str
    summary: str
    importance: int = Field(ge=1, le=100)
    category: CategoryName


class AnalysisResult(BaseModel):
    title: str
    analysis: str
    importance: int = Field(ge=1, le=100)
    category: CategoryName


class IdeasResult(BaseModel):
    title: str
    summary: str
    ideas: list[str] = Field(min_length=3, max_length=7)
    category: CategoryName


class BaseContentResponse(BaseModel):
    input_type: Literal["text", "url", "pdf"]
    title: str
    category: CategoryName


class SummaryContentResponse(BaseContentResponse):
    summary: str
    importance: int = Field(ge=1, le=100)


class AnalysisContentResponse(BaseContentResponse):
    analysis: str
    importance: int = Field(ge=1, le=100)


class IdeasContentResponse(BaseContentResponse):
    summary: str
    ideas: list[str] = Field(min_length=3, max_length=7)


class ChatRequest(BaseModel):
    """The structure of a chat request coming from a user or client."""

    query: str = Field(
        ..., description="The user's question or message.",
        min_length=1, max_length=1000
    )
    user_id: str | None = Field(
        default="anonymous",
        description="Identifier for the user to maintain conversation history."
    )


class ChatSource(BaseModel):
    """Represent one source chunk retrieved from the internal knowledge base."""

    source: str | None = None
    source_type: str | None = None
    chunk_index: int | None = None
    chunk_count: int | None = None
    score: float


class ChatResponse(BaseModel):
    """Return the assistant answer together with execution provenance."""

    answer: str = Field(description="The final answer from the AI agent.")
    internal_search_performed: bool = False
    web_search_performed: bool = False
    other_tools_performed: bool = False
    internal_sources: list[ChatSource] = Field(default_factory=list)
    current_datetime_tool_performed: bool = False
