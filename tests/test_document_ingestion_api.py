import asyncio

from fastapi.testclient import TestClient

from app.api.v1.endpoints import ingestion as ingestion_endpoint
from app.api.v1.endpoints.ingestion import get_document_ingestion_service
from app.auth.security import create_access_token
from app.config import settings
from app.main import create_app
from app.models.schemas import (
    DocumentIngestionResponse,
    NormalizedContent,
)


TEST_JWT_SECRET = "ingestion-api-test-jwt-secret-0123456789abcdef"


class FakeIngestionService:
    """Capture normalized ingestion requests without contacting Qdrant."""

    def __init__(self):
        self.received = []

    async def ingest(self, content):
        self.received.append(content)

        return DocumentIngestionResponse(
            source_type=content.source_type,
            source=content.source,
            visibility=content.visibility,
            chunks_created=1,
            document_ids=["test-document-1"],
        )


def create_test_client(
    service: FakeIngestionService,
    monkeypatch,
) -> TestClient:
    """Create an app with a mocked ingestion service and JWT auth enabled."""
    monkeypatch.setattr(settings, "jwt_secret", TEST_JWT_SECRET)
    monkeypatch.setattr(settings, "api_key_hashes", {})

    application = create_app(use_in_memory=True)

    application.dependency_overrides[
        get_document_ingestion_service
    ] = lambda: service

    return TestClient(application)


def _seed_user_and_headers(
    client: TestClient,
    *,
    username: str,
    role: str,
    status: str = "active",
) -> tuple[dict, dict[str, str]]:
    """Create a user in the in-memory auth repository and return Bearer headers."""
    repo = client.app.state.auth_repository
    user = asyncio.run(
        repo.create_user(
            username=username,
            email=f"{username}@example.com",
            password_hash="not-used-for-jwt-auth-test",
            role=role,
            status=status,
        )
    )
    token = create_access_token(user_id=user["id"], role=user["role"])
    return user, {"Authorization": f"Bearer {token}"}


def test_admin_can_ingest_text_with_default_private_visibility(monkeypatch):
    service = FakeIngestionService()

    with create_test_client(service, monkeypatch) as client:
        admin, headers = _seed_user_and_headers(
            client, username="admin_uploader", role="admin"
        )
        response = client.post(
            "/api/v1/documents/ingest",
            json={
                "text": "Test content for document ingestion.",
                "source": "test-guide.txt",
            },
            headers=headers,
        )

    assert response.status_code == 200
    body = response.json()
    assert body["source_type"] == "text"
    assert body["visibility"] == "private"
    assert body["chunks_created"] == 1
    assert service.received[0].content == "Test content for document ingestion."
    assert service.received[0].user_id == admin["id"]
    assert service.received[0].visibility == "private"


def test_admin_can_ingest_shared_text(monkeypatch):
    service = FakeIngestionService()

    with create_test_client(service, monkeypatch) as client:
        admin, headers = _seed_user_and_headers(
            client, username="admin_shared", role="admin"
        )
        response = client.post(
            "/api/v1/documents/ingest",
            json={
                "text": "Shared company handbook content.",
                "source": "handbook.txt",
                "visibility": "shared",
            },
            headers=headers,
        )

    assert response.status_code == 200
    body = response.json()
    assert body["visibility"] == "shared"
    assert service.received[0].user_id == admin["id"]
    assert service.received[0].visibility == "shared"


def test_ordinary_user_cannot_ingest_text(monkeypatch):
    """Non-admin users must receive 403 Forbidden from text/URL ingestion."""
    service = FakeIngestionService()

    with create_test_client(service, monkeypatch) as client:
        _user, headers = _seed_user_and_headers(
            client, username="regular_user", role="user"
        )
        response = client.post(
            "/api/v1/documents/ingest",
            json={
                "text": "Unauthorized upload attempt.",
                "visibility": "shared",
            },
            headers=headers,
        )

    assert response.status_code == 403
    assert service.received == []


def test_ordinary_user_cannot_ingest_pdf(monkeypatch):
    """Non-admin users must receive 403 Forbidden from PDF ingestion."""
    service = FakeIngestionService()

    with create_test_client(service, monkeypatch) as client:
        _user, headers = _seed_user_and_headers(
            client, username="regular_pdf_user", role="user"
        )
        response = client.post(
            "/api/v1/documents/ingest-pdf",
            files={
                "file": (
                    "sample.pdf",
                    b"%PDF-1.4 test content",
                    "application/pdf",
                )
            },
            data={"visibility": "shared"},
            headers=headers,
        )

    assert response.status_code == 403
    assert service.received == []


def test_suspended_admin_cannot_ingest(monkeypatch):
    """A suspended admin account must be rejected with 403."""
    service = FakeIngestionService()

    with create_test_client(service, monkeypatch) as client:
        _admin, headers = _seed_user_and_headers(
            client, username="suspended_admin", role="admin", status="suspended"
        )
        response = client.post(
            "/api/v1/documents/ingest",
            json={"text": "Suspended admin upload."},
            headers=headers,
        )

    assert response.status_code == 403
    assert service.received == []


def test_ingest_url(monkeypatch):
    service = FakeIngestionService()

    async def fake_normalize_content(request):
        return NormalizedContent(
            content="Fetched content for testing.",
            source_type="url",
            source=str(request.url),
            source_language="en",
        )

    monkeypatch.setattr(
        ingestion_endpoint,
        "normalize_content",
        fake_normalize_content,
    )

    with create_test_client(service, monkeypatch) as client:
        admin, headers = _seed_user_and_headers(
            client, username="admin_url", role="admin"
        )
        response = client.post(
            "/api/v1/documents/ingest",
            json={
                "url": "https://example.com/article",
                "visibility": "shared",
            },
            headers=headers,
        )

    assert response.status_code == 200
    body = response.json()
    assert body["source_type"] == "url"
    assert body["source"] == "https://example.com/article"
    assert body["visibility"] == "shared"
    assert service.received[0].user_id == admin["id"]
    assert service.received[0].visibility == "shared"


def test_ingest_pdf_with_shared_visibility(monkeypatch):
    service = FakeIngestionService()

    monkeypatch.setattr(
        ingestion_endpoint,
        "extract_text_from_pdf",
        lambda _path: (
            "متن آزمایشی برای ورود PDF",
            [
                {
                    "page": 0,
                    "text": "متن آزمایشی برای ورود PDF",
                }
            ],
        ),
    )

    monkeypatch.setattr(
        ingestion_endpoint,
        "detect_language",
        lambda _text: "fa",
    )

    with create_test_client(service, monkeypatch) as client:
        admin, headers = _seed_user_and_headers(
            client, username="admin_pdf", role="admin"
        )
        response = client.post(
            "/api/v1/documents/ingest-pdf",
            files={
                "file": (
                    "sample.pdf",
                    b"%PDF-1.4 test content",
                    "application/pdf",
                )
            },
            data={"visibility": "shared"},
            headers=headers,
        )

    assert response.status_code == 200
    body = response.json()
    assert body["source_type"] == "pdf"
    assert body["source"] == "sample.pdf"
    assert body["visibility"] == "shared"
    assert service.received[0].content == "متن آزمایشی برای ورود PDF"
    assert service.received[0].pages[0]["page"] == 0
    assert service.received[0].user_id == admin["id"]
    assert service.received[0].visibility == "shared"


def test_ingest_pdf_rejects_non_pdf_file(monkeypatch):
    service = FakeIngestionService()

    with create_test_client(service, monkeypatch) as client:
        _admin, headers = _seed_user_and_headers(
            client, username="admin_non_pdf", role="admin"
        )
        response = client.post(
            "/api/v1/documents/ingest-pdf",
            files={
                "file": (
                    "notes.txt",
                    b"not a PDF",
                    "text/plain",
                )
            },
            headers=headers,
        )

    assert response.status_code == 415
    assert service.received == []


def test_ingest_rejects_blank_text(monkeypatch):
    service = FakeIngestionService()

    with create_test_client(service, monkeypatch) as client:
        _admin, headers = _seed_user_and_headers(
            client, username="admin_blank", role="admin"
        )
        response = client.post(
            "/api/v1/documents/ingest",
            json={
                "text": "   ",
            },
            headers=headers,
        )

    assert response.status_code == 422
    assert service.received == []


def test_ingest_rejects_invalid_visibility_value(monkeypatch):
    service = FakeIngestionService()

    with create_test_client(service, monkeypatch) as client:
        _admin, headers = _seed_user_and_headers(
            client, username="admin_bad_vis", role="admin"
        )
        response = client.post(
            "/api/v1/documents/ingest",
            json={
                "text": "Valid text.",
                "visibility": "everyone",
            },
            headers=headers,
        )

    assert response.status_code == 422
    assert service.received == []


def test_ingestion_requires_authentication(monkeypatch):
    service = FakeIngestionService()

    with create_test_client(service, monkeypatch) as client:
        response = client.post(
            "/api/v1/documents/ingest",
            json={
                "text": "Unauthenticated ingestion must be rejected.",
            },
        )

    assert response.status_code == 401
    assert service.received == []


def test_client_cannot_choose_document_owner(monkeypatch):
    service = FakeIngestionService()

    with create_test_client(service, monkeypatch) as client:
        _admin, headers = _seed_user_and_headers(
            client, username="admin_owner_check", role="admin"
        )
        response = client.post(
            "/api/v1/documents/ingest",
            json={
                "text": "Try to set another owner.",
                "user_id": "some-other-user",
            },
            headers=headers,
        )

    assert response.status_code == 422
    assert service.received == []
