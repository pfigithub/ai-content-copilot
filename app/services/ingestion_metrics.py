"""Safe, privacy-preserving performance metrics and progress hooks for ingestion."""

from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import json
import logging
from typing import Any


@dataclass
class IngestionMetrics:
    """Collect phase-by-phase timings and counts without storing document text."""

    source_type: str
    file_size_bytes: int | None = None
    page_count: int | None = None
    char_count: int = 0
    chunk_count: int = 0

    pdf_extract_seconds: float | None = None
    normalize_seconds: float | None = None
    language_detect_seconds: float | None = None

    guardrail_seconds: float | None = None
    guardrail_chunks_total: int = 0
    guardrail_model_calls: int = 0
    guardrail_blocked: bool = False

    split_seconds: float | None = None

    embedding_seconds: float | None = None
    embedding_calls: int = 0
    embedding_texts_count: int = 0

    qdrant_upsert_seconds: float | None = None
    qdrant_cleanup_seconds: float | None = None
    total_seconds: float | None = None

    status: str = "ok"
    error_stage: str | None = None
    error_type: str | None = None

    @staticmethod
    def _round_optional(value: float | None) -> float | None:
        return round(value, 4) if value is not None else None

    def to_safe_dict(self) -> dict[str, Any]:
        """Serialize only numeric timings, counts, and error class names."""
        return {
            "source_type": self.source_type,
            "status": self.status,
            "file_size_bytes": self.file_size_bytes,
            "page_count": self.page_count,
            "char_count": self.char_count,
            "chunk_count": self.chunk_count,
            "timings_seconds": {
                "pdf_extract": self._round_optional(self.pdf_extract_seconds),
                "normalize": self._round_optional(self.normalize_seconds),
                "language_detect": self._round_optional(
                    self.language_detect_seconds
                ),
                "guardrail": self._round_optional(self.guardrail_seconds),
                "split": self._round_optional(self.split_seconds),
                "embedding": self._round_optional(self.embedding_seconds),
                "qdrant_upsert": self._round_optional(
                    self.qdrant_upsert_seconds
                ),
                "qdrant_cleanup": self._round_optional(
                    self.qdrant_cleanup_seconds
                ),
                "total": self._round_optional(self.total_seconds),
            },
            "guardrail": {
                "chunks_total": self.guardrail_chunks_total,
                "model_calls": self.guardrail_model_calls,
                "blocked": self.guardrail_blocked,
            },
            "embedding": {
                "calls": self.embedding_calls,
                "texts_count": self.embedding_texts_count,
            },
            "error": {
                "stage": self.error_stage,
                "type": self.error_type,
            }
            if self.error_stage or self.error_type
            else None,
        }


ProgressCallback = Callable[[int, int], Awaitable[None]]

_current_ingestion_metrics: ContextVar[IngestionMetrics | None] = ContextVar(
    "current_ingestion_metrics",
    default=None,
)

_current_progress_callback: ContextVar[ProgressCallback | None] = ContextVar(
    "current_ingestion_progress_callback",
    default=None,
)


def get_current_ingestion_metrics() -> IngestionMetrics | None:
    """Return the active IngestionMetrics instance for the current context."""
    return _current_ingestion_metrics.get()


@contextmanager
def ingestion_metrics_scope(
    metrics: IngestionMetrics,
) -> Iterator[IngestionMetrics]:
    """Bind an IngestionMetrics collector to the active async/thread context."""
    token = _current_ingestion_metrics.set(metrics)
    try:
        yield metrics
    finally:
        _current_ingestion_metrics.reset(token)


@contextmanager
def ingestion_progress_scope(
    callback: ProgressCallback,
) -> Iterator[ProgressCallback]:
    """Bind an async progress callback (completed, total) for durable job updates."""
    token = _current_progress_callback.set(callback)
    try:
        yield callback
    finally:
        _current_progress_callback.reset(token)


async def report_ingestion_progress(completed: int, total: int) -> None:
    """Notify the active durable job worker of incremental guardrail progress."""
    callback = _current_progress_callback.get()
    if callback is not None:
        await callback(completed, total)


def log_ingestion_metrics(
    target_logger: logging.Logger,
    metrics: IngestionMetrics,
) -> None:
    """Emit a single structured, content-free metrics log entry."""
    payload = json.dumps(metrics.to_safe_dict(), ensure_ascii=True)
    if metrics.status == "ok":
        target_logger.info("Ingestion metrics: %s", payload)
    else:
        target_logger.warning("Ingestion metrics: %s", payload)
