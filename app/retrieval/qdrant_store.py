"""Visibility-aware, tenant-safe document storage and retrieval in Qdrant."""

import time
from uuid import uuid4

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.models import (
    FieldCondition,
    Filter,
    MatchValue,
    Range,
)

from app.config import settings
from app.retrieval.ollama_embedding_provider import OllamaEmbeddingProvider
from app.services.ingestion_metrics import get_current_ingestion_metrics


VALID_DOCUMENT_VISIBILITIES = frozenset({"shared", "private"})


class _TimingEmbeddings(Embeddings):
    """Transparent Embeddings proxy that isolates embedding time during upsert."""

    def __init__(self, inner: Embeddings) -> None:
        self._inner = inner
        self._recording = True
        self.total_embed_seconds: float = 0.0
        self.embed_calls: int = 0
        self.texts_embedded: int = 0

    def stop_recording(self) -> None:
        """Stop timing after ingestion upsert completes."""
        self._recording = False

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Delegate document embedding while recording batch latency and volume."""
        if not self._recording:
            return self._inner.embed_documents(texts)

        start = time.perf_counter()
        vectors = self._inner.embed_documents(texts)
        self.total_embed_seconds += time.perf_counter() - start
        self.embed_calls += 1
        self.texts_embedded += len(texts)
        return vectors

    def embed_query(self, text: str) -> list[float]:
        """Delegate query embedding while recording latency during ingestion setup."""
        if not self._recording:
            return self._inner.embed_query(text)

        start = time.perf_counter()
        vector = self._inner.embed_query(text)
        self.total_embed_seconds += time.perf_counter() - start
        self.embed_calls += 1
        return vector

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        """Delegate async document embedding directly to the wrapped provider."""
        return await self._inner.aembed_documents(texts)

    async def aembed_query(self, text: str) -> list[float]:
        """Delegate async query embedding directly to the wrapped provider."""
        return await self._inner.aembed_query(text)


class QdrantStore:
    """Provide visibility-aware, tenant-safe document storage and retrieval in Qdrant."""

    def __init__(self, collection_name: str | None = None):
        """Initialize the Qdrant client and embedding provider."""

        self.client = QdrantClient(url=settings.qdrant_url)

        embedding_provider = OllamaEmbeddingProvider()
        self.embeddings = embedding_provider.embeddings

        self.collection_name = (
            collection_name
            if collection_name is not None
            else settings.qdrant_collection
        )

        self.store: QdrantVectorStore | None = None

    @staticmethod
    def _validate_user_id(user_id: str | None) -> str:
        """Reject missing or malformed tenant identifiers."""

        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError(
                "Security Error: a valid user_id is required."
            )

        return user_id.strip()

    @staticmethod
    def build_access_filter(user_id: str) -> Filter:
        """Build the Qdrant access filter for an authenticated user.

        A document is readable if and only if:
          - its visibility is 'shared', OR
          - its visibility is 'private' AND owner_user_id == user_id.

        Documents missing visibility metadata match neither branch (fail-closed).
        """
        tenant_id = QdrantStore._validate_user_id(user_id)

        return Filter(
            should=[
                FieldCondition(
                    key="metadata.visibility",
                    match=MatchValue(value="shared"),
                ),
                Filter(
                    must=[
                        FieldCondition(
                            key="metadata.visibility",
                            match=MatchValue(value="private"),
                        ),
                        FieldCondition(
                            key="metadata.owner_user_id",
                            match=MatchValue(value=tenant_id),
                        ),
                    ]
                ),
            ]
        )

    def _get_store(self) -> QdrantVectorStore:
        """Create the vector-store adapter lazily."""

        if self.store is None:
            self.store = QdrantVectorStore.from_existing_collection(
                collection_name=self.collection_name,
                embedding=self.embeddings,
                url=settings.qdrant_url,
            )

        return self.store

    def add_documents(
        self,
        documents: list[Document],
        ids: list[str] | None = None,
        *,
        user_id: str,
    ) -> list[str]:
        """Store documents only when every document has valid owner and visibility."""

        tenant_id = self._validate_user_id(user_id)

        if not documents:
            if ids:
                raise ValueError(
                    "IDs cannot be supplied when documents are empty."
                )
            return []

        for index, document in enumerate(documents):
            metadata = document.metadata

            if (
                metadata.get("owner_user_id") != tenant_id
                or metadata.get("user_id") != tenant_id
            ):
                raise ValueError(
                    f"Document at index {index} does not belong to "
                    "the authenticated tenant."
                )

            visibility = metadata.get("visibility")
            if visibility not in VALID_DOCUMENT_VISIBILITIES:
                raise ValueError(
                    f"Document at index {index} has an invalid visibility "
                    f"(expected 'shared' or 'private')."
                )

            source_id = metadata.get("source_id")
            if not isinstance(source_id, str) or not source_id.strip():
                raise ValueError(
                    f"Document at index {index} is missing source_id metadata."
                )

            chunk_index = metadata.get("chunk_index")
            if not isinstance(chunk_index, int) or chunk_index < 1:
                raise ValueError(
                    f"Document at index {index} has an invalid chunk_index."
                )

        if ids is None:
            document_ids = [
                str(uuid4())
                for _ in documents
            ]
        else:
            if len(ids) != len(documents):
                raise ValueError(
                    "The number of IDs must match the number of documents."
                )

            if any(
                not isinstance(document_id, str) or not document_id.strip()
                for document_id in ids
            ):
                raise ValueError(
                    "Document IDs cannot be empty."
                )

            if len(set(ids)) != len(ids):
                raise ValueError(
                    "Document IDs must be unique within a batch."
                )

            document_ids = list(ids)

        metrics = get_current_ingestion_metrics()
        timing_wrapper: _TimingEmbeddings | None = None
        embedding_for_upsert = self.embeddings

        if metrics is not None and isinstance(self.embeddings, Embeddings):
            timing_wrapper = _TimingEmbeddings(self.embeddings)
            embedding_for_upsert = timing_wrapper

        start_total = time.perf_counter()
        try:
            self.store = QdrantVectorStore.from_documents(
                documents=documents,
                embedding=embedding_for_upsert,
                url=settings.qdrant_url,
                collection_name=self.collection_name,
                ids=document_ids,
                batch_size=settings.ingestion_embedding_batch_size,
            )
        finally:
            total_add_seconds = time.perf_counter() - start_total
            if timing_wrapper is not None:
                timing_wrapper.stop_recording()
                if metrics is not None:
                    metrics.embedding_seconds = (
                        timing_wrapper.total_embed_seconds
                    )
                    metrics.embedding_calls = timing_wrapper.embed_calls
                    metrics.embedding_texts_count = (
                        timing_wrapper.texts_embedded
                    )
                    metrics.qdrant_upsert_seconds = max(
                        0.0,
                        total_add_seconds - timing_wrapper.total_embed_seconds,
                    )
            elif metrics is not None:
                metrics.qdrant_upsert_seconds = total_add_seconds

        return document_ids

    def delete_chunks_after(
        self,
        source_id: str,
        last_chunk_index: int,
        *,
        user_id: str,
    ) -> None:
        """Delete obsolete chunks only within the owning tenant."""

        tenant_id = self._validate_user_id(user_id)

        if not isinstance(source_id, str) or not source_id.strip():
            raise ValueError("Source ID cannot be empty.")

        if last_chunk_index < 0:
            raise ValueError(
                "Last chunk index cannot be negative."
            )

        if not self.client.collection_exists(
            collection_name=self.collection_name
        ):
            return

        self.client.delete(
            collection_name=self.collection_name,
            points_selector=Filter(
                must=[
                    FieldCondition(
                        key="metadata.owner_user_id",
                        match=MatchValue(value=tenant_id),
                    ),
                    FieldCondition(
                        key="metadata.source_id",
                        match=MatchValue(value=source_id),
                    ),
                    FieldCondition(
                        key="metadata.chunk_index",
                        range=Range(gt=last_chunk_index),
                    ),
                ],
            ),
            wait=True,
        )

    async def similarity_search_with_score(
        self,
        query: str,
        k: int = 4,
        score_threshold: float | None = None,
        user_id: str | None = None,
    ) -> list[tuple[Document, float]]:
        """Retrieve shared documents and private documents owned by user_id."""

        tenant_id = self._validate_user_id(user_id)

        if not query or not query.strip():
            raise ValueError("Query cannot be empty.")

        if k <= 0:
            raise ValueError(
                "k must be greater than zero."
            )

        if (
            score_threshold is not None
            and not 0 <= score_threshold <= 1
        ):
            raise ValueError(
                "score_threshold must be between 0 and 1."
            )

        search_filter = self.build_access_filter(tenant_id)

        return await self._get_store().asimilarity_search_with_score(
            query,
            k=k,
            score_threshold=score_threshold,
            filter=search_filter,
        )
