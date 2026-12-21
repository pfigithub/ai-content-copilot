import asyncio
import json
import logging
import time
from types import SimpleNamespace

import pytest
from langchain_core.embeddings import Embeddings

from app.models.schemas import NormalizedContent
from app.retrieval.qdrant_store import QdrantStore
from app.services.document_ingestion_service import DocumentIngestionService
from app.services.guardrail_service import (
    IngestionGuardrail,
    IngestionSecurityAssessment,
    SecurityViolationError,
)
from app.services.ingestion_metrics import (
    IngestionMetrics,
    ingestion_metrics_scope,
    log_ingestion_metrics,
)


class FakeIngestionGuardrailModel:
    """Deterministic fake model that simulates per-chunk classification."""

    def __init__(self, fail_on_call: int | None = None, raise_on_call: int | None = None):
        self.calls = 0
        self.fail_on_call = fail_on_call
        self.raise_on_call = raise_on_call

    def with_structured_output(self, schema):
        return self

    async def ainvoke(self, messages):
        self.calls += 1
        if self.raise_on_call == self.calls:
            raise TimeoutError("simulated timeout")
        if self.fail_on_call == self.calls:
            return IngestionSecurityAssessment(
                is_safe=False,
                reason="Simulated prompt injection.",
            )
        return IngestionSecurityAssessment(is_safe=True, reason="Safe")


class FakeTimedEmbeddings(Embeddings):
    """Fake LangChain Embeddings subclass with a tiny measurable delay."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        time.sleep(0.01)
        return [[0.1, 0.2, 0.3] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [0.1, 0.2, 0.3]


def test_guardrail_records_calls_and_never_logs_document_content(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    monkeypatch.delenv("APP_ENV", raising=False)
    secret_marker = "CONFIDENTIAL_DOC_BODY_991827"
    document_text = (f"{secret_marker} " * 400).strip()  # > 8,000 chars -> 3 chunks

    fake_model = FakeIngestionGuardrailModel()
    guardrail = IngestionGuardrail(model=fake_model)
    metrics = IngestionMetrics(source_type="pdf", char_count=len(document_text))

    with caplog.at_level(logging.INFO):
        with ingestion_metrics_scope(metrics):
            asyncio.run(guardrail.verify_safe_document(document_text))
        log_ingestion_metrics(logging.getLogger("test.metrics"), metrics)

    assert metrics.status == "ok"
    assert metrics.guardrail_chunks_total == 3
    assert metrics.guardrail_model_calls == 3
    assert metrics.guardrail_blocked is False
    assert metrics.guardrail_seconds is not None
    assert metrics.guardrail_seconds >= 0.0

    serialized = json.dumps(metrics.to_safe_dict())
    assert secret_marker not in serialized
    assert secret_marker not in caplog.text


def test_guardrail_records_blocked_status_and_raises(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.delenv("APP_ENV", raising=False)
    document_text = "A" * 9000  # 3 chunks of 4,000 chars

    fake_model = FakeIngestionGuardrailModel(fail_on_call=2)
    guardrail = IngestionGuardrail(model=fake_model)
    metrics = IngestionMetrics(source_type="pdf", char_count=len(document_text))

    with ingestion_metrics_scope(metrics):
        with pytest.raises(SecurityViolationError):
            asyncio.run(guardrail.verify_safe_document(document_text))

    assert metrics.status == "blocked"
    assert metrics.guardrail_blocked is True
    assert metrics.guardrail_chunks_total == 3
    assert metrics.guardrail_model_calls == 2
    assert metrics.error_stage == "guardrail"
    assert metrics.error_type == "SecurityViolationError"


def test_guardrail_records_unexpected_error_type(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.delenv("APP_ENV", raising=False)
    fake_model = FakeIngestionGuardrailModel(raise_on_call=1)
    guardrail = IngestionGuardrail(model=fake_model)
    metrics = IngestionMetrics(source_type="text", char_count=50)

    with ingestion_metrics_scope(metrics):
        with pytest.raises(TimeoutError):
            asyncio.run(guardrail.verify_safe_document("Short safe text."))

    assert metrics.status == "error"
    assert metrics.error_stage == "guardrail"
    assert metrics.error_type == "TimeoutError"


def test_qdrant_and_ingestion_separate_embedding_and_upsert_timings(
    monkeypatch: pytest.MonkeyPatch,
):
    class FakeQdrantClient:
        def __init__(self, **kwargs):
            pass

        def collection_exists(self, collection_name: str) -> bool:
            return True

        def delete(self, **kwargs) -> None:
            time.sleep(0.005)

    class FakeVectorStore:
        @classmethod
        def from_documents(cls, *, documents, embedding, **kwargs):
            # Simulate LangChain batching embeddings then inserting into Qdrant
            embedding.embed_documents([doc.page_content for doc in documents])
            time.sleep(0.01)
            return cls()

    monkeypatch.setattr(
        "app.retrieval.qdrant_store.QdrantClient",
        FakeQdrantClient,
    )
    monkeypatch.setattr(
        "app.retrieval.qdrant_store.OllamaEmbeddingProvider",
        lambda: SimpleNamespace(embeddings=FakeTimedEmbeddings()),
    )
    monkeypatch.setattr(
        "app.retrieval.qdrant_store.QdrantVectorStore",
        FakeVectorStore,
    )

    store = QdrantStore(collection_name="metrics_test_collection")
    service = DocumentIngestionService(store=store)

    content = NormalizedContent(
        content=("Water conservation and irrigation research text. " * 40).strip(),
        source_type="text",
        source="metrics-doc.txt",
        user_id="tenant-metrics",
    )

    metrics = IngestionMetrics(source_type="text", char_count=len(content.content))

    with ingestion_metrics_scope(metrics):
        response = asyncio.run(
            service.ingest(content, chunk_size=200, chunk_overlap=20)
        )

    assert response.chunks_created > 1
    assert metrics.chunk_count == response.chunks_created
    assert metrics.split_seconds is not None and metrics.split_seconds >= 0.0
    assert metrics.embedding_calls == 1
    assert metrics.embedding_texts_count == response.chunks_created
    assert metrics.embedding_seconds is not None and metrics.embedding_seconds >= 0.008
    assert metrics.qdrant_upsert_seconds is not None and metrics.qdrant_upsert_seconds >= 0.008
    assert metrics.qdrant_cleanup_seconds is not None and metrics.qdrant_cleanup_seconds >= 0.003
