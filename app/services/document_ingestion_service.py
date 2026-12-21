import asyncio
import hashlib
import time
from uuid import NAMESPACE_URL, uuid5

from app.models.schemas import (
    DocumentIngestionResponse,
    DocumentVisibility,
    NormalizedContent,
)
from app.retrieval.document_splitter import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    split_document,
)
from app.retrieval.qdrant_store import (
    QdrantStore,
    VALID_DOCUMENT_VISIBILITIES,
)
from app.services.ingestion_metrics import get_current_ingestion_metrics


class DocumentIngestionService:
    """Coordinate tenant-safe, visibility-aware document splitting and storage."""

    def __init__(self, store: QdrantStore | None = None):
        """Use the supplied vector store or create the default store."""

        self.store = (
            store
            if store is not None
            else QdrantStore()
        )

    @staticmethod
    def _validate_user_id(user_id: str | None) -> str:
        """Require a server-assigned owner before document ingestion."""

        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError(
                "Security Error: user_id is required for document ingestion."
            )

        return user_id.strip()

    @staticmethod
    def _validate_visibility(visibility: str | None) -> DocumentVisibility:
        """Accept only explicit 'shared' or 'private' visibility scopes."""

        if visibility not in VALID_DOCUMENT_VISIBILITIES:
            raise ValueError(
                "Security Error: visibility must be 'shared' or 'private'."
            )

        return visibility

    @staticmethod
    def _build_source_id(
        content: NormalizedContent,
        user_id: str,
        visibility: DocumentVisibility,
    ) -> str:
        """Create a deterministic source ID scoped to owner and visibility."""

        if content.source and content.source.strip():
            source_identity = content.source.strip()
        else:
            content_hash = hashlib.sha256(
                content.content.strip().encode("utf-8")
            ).hexdigest()

            source_identity = f"content-sha256:{content_hash}"

        identity = (
            f"ai-content-copilot:"
            f"{user_id}:"
            f"{visibility}:"
            f"{content.source_type}:"
            f"{source_identity}"
        )

        return str(
            uuid5(NAMESPACE_URL, identity)
        )

    async def ingest(
        self,
        content: NormalizedContent,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    ) -> DocumentIngestionResponse:
        """Split, validate, store, and safely replace a scoped document source."""

        if not content.content or not content.content.strip():
            raise ValueError(
                "Content cannot be empty."
            )

        # Never fall back to a shared or anonymous owner.
        user_id = self._validate_user_id(content.user_id)
        visibility = self._validate_visibility(content.visibility)
        metrics = get_current_ingestion_metrics()

        split_start = time.perf_counter()
        try:
            documents = await asyncio.to_thread(
                split_document,
                text=content.content,
                source=content.source,
                source_type=content.source_type,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                pages=content.pages,
            )
        except Exception as exc:
            if metrics is not None and metrics.error_stage is None:
                metrics.status = "error"
                metrics.error_stage = "split"
                metrics.error_type = type(exc).__name__
            raise
        finally:
            if metrics is not None:
                metrics.split_seconds = time.perf_counter() - split_start

        if metrics is not None:
            metrics.chunk_count = len(documents)

        source_id = self._build_source_id(
            content=content,
            user_id=user_id,
            visibility=visibility,
        )

        for document in documents:
            document.metadata["source_id"] = source_id
            document.metadata["owner_user_id"] = user_id
            document.metadata["user_id"] = user_id
            document.metadata["visibility"] = visibility

        document_ids = [
            str(
                uuid5(
                    NAMESPACE_URL,
                    f"{source_id}:chunk:{document.metadata['chunk_index']}",
                )
            )
            for document in documents
        ]

        try:
            stored_ids = await asyncio.to_thread(
                self.store.add_documents,
                documents,
                document_ids,
                user_id=user_id,
            )
        except Exception as exc:
            if metrics is not None and metrics.error_stage is None:
                metrics.status = "error"
                metrics.error_stage = "embedding_or_qdrant_upsert"
                metrics.error_type = type(exc).__name__
            raise

        if stored_ids != document_ids:
            if metrics is not None:
                metrics.status = "error"
                metrics.error_stage = "qdrant_upsert"
                metrics.error_type = "RuntimeError"
            raise RuntimeError(
                "The vector store returned IDs that do not match "
                "the requested document IDs."
            )

        # Remove stale chunks only after the new chunks have been stored.
        cleanup_start = time.perf_counter()
        try:
            await asyncio.to_thread(
                self.store.delete_chunks_after,
                source_id,
                len(documents),
                user_id=user_id,
            )
        except Exception as exc:
            if metrics is not None and metrics.error_stage is None:
                metrics.status = "error"
                metrics.error_stage = "qdrant_cleanup"
                metrics.error_type = type(exc).__name__
            raise
        finally:
            if metrics is not None:
                metrics.qdrant_cleanup_seconds = (
                    time.perf_counter() - cleanup_start
                )

        return DocumentIngestionResponse(
            source_type=content.source_type,
            source=content.source,
            visibility=visibility,
            chunks_created=len(documents),
            document_ids=stored_ids,
        )
