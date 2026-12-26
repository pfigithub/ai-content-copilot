"""Constants shared across the Streamlit frontend."""

import os


API_BASE = os.getenv(
    "API_BASE_URL",
    "http://127.0.0.1:8000",
).rstrip("/")

# Auth endpoints
AUTH_LOGIN = f"{API_BASE}/api/v1/auth/login"
AUTH_REGISTER = f"{API_BASE}/api/v1/auth/register"
AUTH_ME = f"{API_BASE}/api/v1/auth/me"
AUTH_LOGOUT = f"{API_BASE}/api/v1/auth/logout"
AUTH_REFRESH = f"{API_BASE}/api/v1/auth/refresh"
AUTH_CHANGE_PASSWORD = f"{API_BASE}/api/v1/auth/change-password"
AUTH_CHANGE_USERNAME = f"{API_BASE}/api/v1/auth/change-username"

# Password reset flow (security question + admin approval)
AUTH_PASSWORD_RESET_INITIATE = (
    f"{API_BASE}/api/v1/auth/password-reset/initiate"
)
AUTH_PASSWORD_RESET_ANSWER = (
    f"{API_BASE}/api/v1/auth/password-reset/answer"
)
AUTH_PASSWORD_RESET_STATUS = (
    f"{API_BASE}/api/v1/auth/password-reset/status"
)
AUTH_PASSWORD_RESET_CONFIRM = (
    f"{API_BASE}/api/v1/auth/password-reset/confirm"
)

# Admin endpoints
AUTH_ADMIN_USERS = f"{API_BASE}/api/v1/auth/admin/users"
AUTH_ADMIN_PASSWORD_RESETS = (
    f"{API_BASE}/api/v1/auth/admin/password-resets"
)

# Content & synchronous ingestion endpoints
CHAT_URL = f"{API_BASE}/api/v1/chat/"
CONTENT_ANALYZE = f"{API_BASE}/api/v1/content/analyze-content"
CONTENT_PDF = f"{API_BASE}/api/v1/content/analyze-pdf"
INGEST_PDF = f"{API_BASE}/api/v1/documents/ingest-pdf"
INGEST_CONTENT = f"{API_BASE}/api/v1/documents/ingest"

# Durable background ingestion job endpoints (Phase 5)
INGEST_JOBS = f"{API_BASE}/api/v1/documents/jobs"
INGEST_JOB_PDF = f"{API_BASE}/api/v1/documents/jobs/ingest-pdf"
INGEST_JOB_CONTENT = f"{API_BASE}/api/v1/documents/jobs/ingest"

# (connect, read) timeout. Read is long because chat can wait on Ollama.
REQUEST_TIMEOUT = (5, 120)

# Auto-logout after this many seconds of inactivity.
INACTIVITY_TIMEOUT_SECONDS = 30 * 60
