from unittest.mock import AsyncMock, MagicMock

import pytest
from langchain_core.documents import Document
from qdrant_client.models import (
    FieldCondition,
    Filter,
    MatchValue,
)

from app.retrieval.qdrant_store import QdrantStore


def make_document(
    user_id: str = "tenant-a",
    source_id: str = "source-123",
    chunk_index: int = 1,
    visibility: str = "private",
    content: str = "Test content.",
) -> Document:
    """Create a document with the metadata required by visibility-aware isolation."""

    return Document(
        page_content=content,
        metadata={
            "owner_user_id": user_id,
            "user_id": user_id,
            "visibility": visibility,
            "source_id": source_id,
            "source": f"{source_id}.txt",
            "source_type": "text",
            "chunk_index": chunk_index,
            "chunk_count": 1,
        },
    )


def _matches_qdrant_filter(document: Document, qdrant_filter: Filter) -> bool:
    """Evaluate a Qdrant Filter (must / should / FieldCondition) against a Document."""
    payload = {"metadata": document.metadata}

    def eval_condition(condition) -> bool:
        if isinstance(condition, Filter):
            return _matches_qdrant_filter(document, condition)
        if isinstance(condition, FieldCondition):
            parts = condition.key.split(".")
            current = payload
            for part in parts:
                if not isinstance(current, dict) or part not in current:
                    return False
                current = current[part]
            if condition.match is not None:
                return current == condition.match.value
            if condition.range is not None and condition.range.gt is not None:
                return isinstance(current, (int, float)) and current > condition.range.gt
        return False

    if qdrant_filter.must:
        if not all(eval_condition(c) for c in qdrant_filter.must):
            return False

    if qdrant_filter.should:
        if not any(eval_condition(c) for c in qdrant_filter.should):
            return False

    return True


def patch_qdrant_dependencies(monkeypatch):
    """Replace external Qdrant and embedding dependencies with test doubles."""

    captured = {}

    class FakeClient:
        def __init__(self, **kwargs):
            captured["client"] = kwargs

        def collection_exists(self, collection_name):
            return True

        def delete(self, collection_name, points_selector, wait=True):
            captured["delete"] = {
                "collection_name": collection_name,
                "points_selector": points_selector,
                "wait": wait,
            }

    class FakeEmbeddingProvider:
        def __init__(self):
            self.embeddings = object()

    monkeypatch.setattr(
        "app.retrieval.qdrant_store.QdrantClient",
        FakeClient,
    )
    monkeypatch.setattr(
        "app.retrieval.qdrant_store.OllamaEmbeddingProvider",
        FakeEmbeddingProvider,
    )

    return captured


def test_qdrant_store_adds_tenant_owned_documents(monkeypatch):
    """Store documents when owner_user_id, user_id, and visibility are valid."""

    captured = patch_qdrant_dependencies(monkeypatch)

    class FakeVectorStore:
        @classmethod
        def from_documents(cls, **kwargs):
            captured["store"] = kwargs
            return cls()

    monkeypatch.setattr(
        "app.retrieval.qdrant_store.QdrantVectorStore",
        FakeVectorStore,
    )

    store = QdrantStore()
    documents = [make_document(visibility="shared")]

    ids = store.add_documents(
        documents,
        user_id="tenant-a",
    )

    assert len(ids) == 1
    assert captured["store"]["collection_name"] == "content_copilot"
    assert captured["store"]["documents"] == documents
    assert captured["store"]["ids"] == ids


def test_qdrant_store_rejects_document_owned_by_another_tenant(
    monkeypatch,
):
    """A tenant must not insert a document carrying another owner ID."""

    patch_qdrant_dependencies(monkeypatch)

    store = QdrantStore()

    with pytest.raises(ValueError, match="does not belong"):
        store.add_documents(
            [make_document(user_id="tenant-b")],
            user_id="tenant-a",
        )


def test_qdrant_store_rejects_invalid_or_missing_visibility(monkeypatch):
    """Every stored chunk must explicitly declare 'shared' or 'private'."""

    patch_qdrant_dependencies(monkeypatch)
    store = QdrantStore()

    missing_vis = make_document()
    missing_vis.metadata.pop("visibility")
    with pytest.raises(ValueError, match="visibility"):
        store.add_documents([missing_vis], user_id="tenant-a")

    bad_vis = make_document(visibility="public")
    with pytest.raises(ValueError, match="visibility"):
        store.add_documents([bad_vis], user_id="tenant-a")


def test_qdrant_store_rejects_missing_source_id(monkeypatch):
    """Every stored chunk must identify its source document."""

    patch_qdrant_dependencies(monkeypatch)

    store = QdrantStore()
    document = make_document()
    document.metadata.pop("source_id")

    with pytest.raises(ValueError, match="source_id"):
        store.add_documents(
            [document],
            user_id="tenant-a",
        )


def test_qdrant_store_deletes_only_tenant_owned_trailing_chunks(
    monkeypatch,
):
    """Stale-chunk cleanup must include the owner_user_id filter."""

    captured = patch_qdrant_dependencies(monkeypatch)
    store = QdrantStore(collection_name="test_collection")

    store.delete_chunks_after(
        source_id="source-123",
        last_chunk_index=2,
        user_id="tenant-a",
    )

    deletion = captured["delete"]
    conditions = deletion["points_selector"].must

    assert deletion["wait"] is True
    assert len(conditions) == 3

    assert conditions[0].key == "metadata.owner_user_id"
    assert conditions[0].match.value == "tenant-a"

    assert conditions[1].key == "metadata.source_id"
    assert conditions[1].match.value == "source-123"

    assert conditions[2].key == "metadata.chunk_index"
    assert conditions[2].range.gt == 2


@pytest.mark.anyio
async def test_qdrant_store_filters_retrieval_by_shared_or_owned_private(
    monkeypatch,
):
    """Search filter must allow shared documents and the caller's own private docs."""

    patch_qdrant_dependencies(monkeypatch)

    expected_results = [
        (make_document(visibility="shared"), 0.81)
    ]

    vector_store = MagicMock()
    vector_store.asimilarity_search_with_score = AsyncMock(
        return_value=expected_results
    )

    vector_store_factory = MagicMock()
    vector_store_factory.from_existing_collection.return_value = vector_store

    monkeypatch.setattr(
        "app.retrieval.qdrant_store.QdrantVectorStore",
        vector_store_factory,
    )

    store = QdrantStore(collection_name="test_collection")

    results = await store.similarity_search_with_score(
        query="A test retrieval query.",
        k=3,
        score_threshold=0.4,
        user_id="tenant-a",
    )

    assert results == expected_results

    expected_filter = Filter(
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
                        match=MatchValue(value="tenant-a"),
                    ),
                ]
            ),
        ]
    )

    vector_store.asimilarity_search_with_score.assert_awaited_once_with(
        "A test retrieval query.",
        k=3,
        score_threshold=0.4,
        filter=expected_filter,
    )


@pytest.mark.anyio
async def test_multi_user_shared_access_and_private_isolation(monkeypatch):
    """Verify actual filter evaluation across admin, user-a, user-b, and legacy docs."""

    patch_qdrant_dependencies(monkeypatch)

    corpus = [
        make_document(
            user_id="admin-1",
            source_id="admin-shared-guide",
            visibility="shared",
            content="Shared company policy.",
        ),
        make_document(
            user_id="admin-1",
            source_id="admin-private-notes",
            visibility="private",
            content="Admin confidential notes.",
        ),
        make_document(
            user_id="user-a",
            source_id="user-a-private-doc",
            visibility="private",
            content="User A private journal.",
        ),
        make_document(
            user_id="user-b",
            source_id="user-b-private-doc",
            visibility="private",
            content="User B private journal.",
        ),
        Document(
            page_content="Legacy document without visibility metadata.",
            metadata={
                "owner_user_id": "admin-1",
                "user_id": "admin-1",
                "source_id": "legacy-unscoped",
                "chunk_index": 1,
            },
        ),
    ]

    class FilteringVectorStore:
        async def asimilarity_search_with_score(
            self, query, k=4, score_threshold=None, filter=None
        ):
            assert filter is not None
            return [
                (doc, 0.9)
                for doc in corpus
                if _matches_qdrant_filter(doc, filter)
            ][:k]

    vector_store_factory = MagicMock()
    vector_store_factory.from_existing_collection.return_value = (
        FilteringVectorStore()
    )

    monkeypatch.setattr(
        "app.retrieval.qdrant_store.QdrantVectorStore",
        vector_store_factory,
    )

    store = QdrantStore(collection_name="isolation_test")

    admin_docs = await store.similarity_search_with_score(
        query="policy and notes", k=10, user_id="admin-1"
    )
    user_a_docs = await store.similarity_search_with_score(
        query="policy and notes", k=10, user_id="user-a"
    )
    user_b_docs = await store.similarity_search_with_score(
        query="policy and notes", k=10, user_id="user-b"
    )

    admin_sources = {doc.metadata["source_id"] for doc, _ in admin_docs}
    user_a_sources = {doc.metadata["source_id"] for doc, _ in user_a_docs}
    user_b_sources = {doc.metadata["source_id"] for doc, _ in user_b_docs}

    assert admin_sources == {"admin-shared-guide", "admin-private-notes"}
    assert user_a_sources == {"admin-shared-guide", "user-a-private-doc"}
    assert user_b_sources == {"admin-shared-guide", "user-b-private-doc"}
    assert "legacy-unscoped" not in admin_sources
    assert "legacy-unscoped" not in user_a_sources


@pytest.mark.anyio
async def test_qdrant_store_rejects_missing_user_id(monkeypatch):
    """Retrieval without a tenant identity must fail closed."""

    patch_qdrant_dependencies(monkeypatch)

    store = QdrantStore(
        collection_name="test_collection"
    )

    with pytest.raises(
        ValueError,
        match="user_id is required",
    ):
        await store.similarity_search_with_score(
            query="Test query.",
            user_id=None,
        )


def test_qdrant_store_rejects_missing_tenant_on_insert(monkeypatch):
    """Insertion without a tenant identity must fail closed."""

    patch_qdrant_dependencies(monkeypatch)

    store = QdrantStore()

    with pytest.raises(
        ValueError,
        match="user_id is required",
    ):
        store.add_documents(
            [make_document()],
            user_id="",
        )


def test_qdrant_store_rejects_missing_tenant_on_delete(monkeypatch):
    """Deletion without a tenant identity must fail closed."""

    patch_qdrant_dependencies(monkeypatch)

    store = QdrantStore()

    with pytest.raises(
        ValueError,
        match="user_id is required",
    ):
        store.delete_chunks_after(
            source_id="source-123",
            last_chunk_index=1,
            user_id="",
        )
