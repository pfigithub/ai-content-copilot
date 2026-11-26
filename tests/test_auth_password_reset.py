"""Integration tests for the security-question password reset flow."""

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def client(monkeypatch):
    """Build a TestClient with a known admin and a working JWT secret."""
    monkeypatch.setenv("APP_ENV", "test")

    from app.config import settings

    monkeypatch.setattr(settings, "jwt_secret", "x" * 64)
    monkeypatch.setattr(settings, "first_superuser_username", "admin")
    monkeypatch.setattr(settings, "first_superuser_password", "adminpass123")
    monkeypatch.setattr(settings, "password_reset_lockout_hours", 24)

    from app.main import create_app

    app = create_app(use_in_memory=True)

    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def registered_user(client):
    """Register and activate a normal user with a security Q&A."""
    resp = client.post(
        "/api/v1/auth/register",
        json={
            "username": "alice",
            "email": "alice@example.com",
            "password": "alicepass123",
            "security_question": "What is your favorite color?",
            "security_answer": "Blue",
        },
    )
    assert resp.status_code == 201
    user_id = resp.json()["id"]

    # Auto-approve via the admin endpoint.
    login = client.post(
        "/api/v1/auth/login",
        json={"username": "admin", "password": "adminpass123"},
    )
    admin_token = login.json()["access_token"]
    client.post(
        f"/api/v1/auth/admin/users/{user_id}/approve",
        headers={"Authorization": f"Bearer {admin_token}"},
    )
    return {"username": "alice", "password": "alicepass123", "id": user_id}


def _admin_token(client) -> str:
    resp = client.post(
        "/api/v1/auth/login",
        json={"username": "admin", "password": "adminpass123"},
    )
    return resp.json()["access_token"]


def test_register_requires_both_question_and_answer(client):
    resp = client.post(
        "/api/v1/auth/register",
        json={
            "username": "bob",
            "email": "bob@example.com",
            "password": "bobpass123",
            "security_question": "Q?",
            # Missing answer.
        },
    )
    assert resp.status_code == 422


def test_register_short_answer_rejected(client):
    resp = client.post(
        "/api/v1/auth/register",
        json={
            "username": "bob",
            "email": "bob@example.com",
            "password": "bobpass123",
            "security_question": "What is your favorite food?",
            "security_answer": "x",  # Too short.
        },
    )
    assert resp.status_code == 422


def test_initiate_returns_security_question(client, registered_user):
    resp = client.post(
        "/api/v1/auth/password-reset/initiate",
        json={"username": registered_user["username"]},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert "request_id" in body
    assert body["security_question"] == "What is your favorite color?"


def test_initiate_unknown_user_returns_404(client):
    resp = client.post(
        "/api/v1/auth/password-reset/initiate",
        json={"username": "does_not_exist"},
    )
    assert resp.status_code == 404


def test_initiate_without_security_question_returns_400(client):
    # Admin account has empty security_question.
    resp = client.post(
        "/api/v1/auth/password-reset/initiate",
        json={"username": "admin"},
    )
    assert resp.status_code == 400


def test_full_happy_path(client, registered_user):
    # 1. Initiate.
    init = client.post(
        "/api/v1/auth/password-reset/initiate",
        json={"username": registered_user["username"]},
    ).json()
    request_id = init["request_id"]

    # 2. Answer correctly (case-insensitive match against "Blue").
    answer = client.post(
        "/api/v1/auth/password-reset/answer",
        json={"request_id": request_id, "answer": "  blue  "},
    )
    assert answer.status_code == 200
    assert answer.json()["status"] == "pending_approval"

    # 3. Status should be pending_approval.
    status_resp = client.get(
        f"/api/v1/auth/password-reset/status/{request_id}"
    )
    assert status_resp.json()["status"] == "pending_approval"

    # 4. Admin approves.
    admin = _admin_token(client)
    approve = client.post(
        f"/api/v1/auth/admin/password-resets/{request_id}/approve",
        headers={"Authorization": f"Bearer {admin}"},
    )
    assert approve.status_code == 204

    # 5. Confirm new password.
    confirm = client.post(
        "/api/v1/auth/password-reset/confirm",
        json={"request_id": request_id, "new_password": "newalice123"},
    )
    assert confirm.status_code == 204

    # 6. Old password no longer works.
    assert client.post(
        "/api/v1/auth/login",
        json={
            "username": registered_user["username"],
            "password": "alicepass123",
        },
    ).status_code == 401

    # 7. New password works.
    assert client.post(
        "/api/v1/auth/login",
        json={
            "username": registered_user["username"],
            "password": "newalice123",
        },
    ).status_code == 200


def test_wrong_answer_decrements_attempts(client, registered_user):
    init = client.post(
        "/api/v1/auth/password-reset/initiate",
        json={"username": registered_user["username"]},
    ).json()

    first = client.post(
        "/api/v1/auth/password-reset/answer",
        json={"request_id": init["request_id"], "answer": "green"},
    )
    assert first.status_code == 401
    assert "2 attempt" in first.json()["detail"]


def test_three_wrong_answers_lock_account(client, registered_user):
    init = client.post(
        "/api/v1/auth/password-reset/initiate",
        json={"username": registered_user["username"]},
    ).json()
    rid = init["request_id"]

    for _ in range(2):
        resp = client.post(
            "/api/v1/auth/password-reset/answer",
            json={"request_id": rid, "answer": "wrong"},
        )
        assert resp.status_code == 401

    third = client.post(
        "/api/v1/auth/password-reset/answer",
        json={"request_id": rid, "answer": "wrong"},
    )
    assert third.status_code == 429

    # A new initiate must now be blocked with 429.
    blocked = client.post(
        "/api/v1/auth/password-reset/initiate",
        json={"username": registered_user["username"]},
    )
    assert blocked.status_code == 429


def test_admin_reject_prevents_confirm(client, registered_user):
    init = client.post(
        "/api/v1/auth/password-reset/initiate",
        json={"username": registered_user["username"]},
    ).json()
    rid = init["request_id"]

    client.post(
        "/api/v1/auth/password-reset/answer",
        json={"request_id": rid, "answer": "Blue"},
    )

    admin = _admin_token(client)
    client.post(
        f"/api/v1/auth/admin/password-resets/{rid}/reject",
        headers={"Authorization": f"Bearer {admin}"},
    )

    confirm = client.post(
        "/api/v1/auth/password-reset/confirm",
        json={"request_id": rid, "new_password": "newalice123"},
    )
    assert confirm.status_code == 400


def test_confirm_before_approval_returns_400(client, registered_user):
    init = client.post(
        "/api/v1/auth/password-reset/initiate",
        json={"username": registered_user["username"]},
    ).json()

    confirm = client.post(
        "/api/v1/auth/password-reset/confirm",
        json={"request_id": init["request_id"], "new_password": "new123456"},
    )
    assert confirm.status_code == 400


def test_new_initiate_expires_prior_request(client, registered_user):
    first = client.post(
        "/api/v1/auth/password-reset/initiate",
        json={"username": registered_user["username"]},
    ).json()

    client.post(
        "/api/v1/auth/password-reset/initiate",
        json={"username": registered_user["username"]},
    )

    # Answering the first request should fail because it is expired.
    old = client.post(
        "/api/v1/auth/password-reset/answer",
        json={"request_id": first["request_id"], "answer": "Blue"},
    )
    assert old.status_code == 400