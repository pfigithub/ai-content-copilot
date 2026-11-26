"""Integration tests for POST /auth/change-username."""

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

    from app.main import create_app

    app = create_app(use_in_memory=True)

    with TestClient(app) as test_client:
        yield test_client


def _login(client: TestClient, username: str, password: str):
    return client.post(
        "/api/v1/auth/login",
        json={"username": username, "password": password},
    )


def _create_second_user(client: TestClient) -> None:
    """Register and approve a second user named 'alice'."""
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

    admin_token = _login(client, "admin", "adminpass123").json()["access_token"]
    client.post(
        f"/api/v1/auth/admin/users/{user_id}/approve",
        headers={"Authorization": f"Bearer {admin_token}"},
    )


def test_change_username_success(client):
    tokens = _login(client, "admin", "adminpass123").json()
    access = tokens["access_token"]

    response = client.post(
        "/api/v1/auth/change-username",
        headers={"Authorization": f"Bearer {access}"},
        json={
            "new_username": "superadmin",
            "current_password": "adminpass123",
        },
    )
    assert response.status_code == 204

    # Old username no longer works.
    assert _login(client, "admin", "adminpass123").status_code == 401

    # New username works with the SAME password.
    assert _login(client, "superadmin", "adminpass123").status_code == 200


def test_change_username_wrong_password(client):
    access = _login(client, "admin", "adminpass123").json()["access_token"]

    response = client.post(
        "/api/v1/auth/change-username",
        headers={"Authorization": f"Bearer {access}"},
        json={
            "new_username": "superadmin",
            "current_password": "wrongpassword",
        },
    )
    assert response.status_code == 400

    # Username is unchanged: the original still works.
    assert _login(client, "admin", "adminpass123").status_code == 200


def test_change_username_noop_rejected(client):
    access = _login(client, "admin", "adminpass123").json()["access_token"]

    response = client.post(
        "/api/v1/auth/change-username",
        headers={"Authorization": f"Bearer {access}"},
        json={
            "new_username": "admin",
            "current_password": "adminpass123",
        },
    )
    assert response.status_code == 422


def test_change_username_duplicate_rejected(client):
    _create_second_user(client)
    access = _login(client, "admin", "adminpass123").json()["access_token"]

    response = client.post(
        "/api/v1/auth/change-username",
        headers={"Authorization": f"Bearer {access}"},
        json={
            "new_username": "alice",
            "current_password": "adminpass123",
        },
    )
    assert response.status_code == 409

    # Admin account is still named 'admin'.
    assert _login(client, "admin", "adminpass123").status_code == 200


def test_change_username_invalid_charset(client):
    access = _login(client, "admin", "adminpass123").json()["access_token"]

    response = client.post(
        "/api/v1/auth/change-username",
        headers={"Authorization": f"Bearer {access}"},
        json={
            "new_username": "bad!name",
            "current_password": "adminpass123",
        },
    )
    assert response.status_code == 422


def test_change_username_requires_auth(client):
    response = client.post(
        "/api/v1/auth/change-username",
        json={
            "new_username": "superadmin",
            "current_password": "adminpass123",
        },
    )
    assert response.status_code == 401


def test_change_username_revokes_refresh_sessions(client):
    tokens = _login(client, "admin", "adminpass123").json()
    old_refresh = tokens["refresh_token"]

    client.post(
        "/api/v1/auth/change-username",
        headers={"Authorization": f"Bearer {tokens['access_token']}"},
        json={
            "new_username": "superadmin",
            "current_password": "adminpass123",
        },
    )

    # Pre-change refresh token must be rejected.
    refresh = client.post(
        "/api/v1/auth/refresh",
        json={"refresh_token": old_refresh},
    )
    assert refresh.status_code == 401