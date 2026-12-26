"""Centralized, validated application configuration loaded from environment."""

import re
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
_USER_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
_PROVIDER_NAME_PATTERN = re.compile(r"^[a-z0-9_-]{0,32}$")


class Settings(BaseSettings):
    """Centralized, validated application settings."""

    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "llama3.1"
    ollama_embedding_model: str = "nomic-embed-text"

    qdrant_url: str = "http://127.0.0.1:6333"
    qdrant_collection: str = "content_copilot"

    # Cloud provider configuration (free-tier by default; never silently billed).
    # Verified active via Phase 3 benchmark (5/5 pass, ~3-4.7s latency).
    gemini_api_key: str | None = None
    gemini_model: str = "gemini-3.5-flash-lite"
    # Optional dedicated Gemini model for guardrails (defaults to gemini_model).
    gemini_guardrail_model: str = ""

    # Model router priority and safety controls.
    # Leave primary/secondary empty or "none" to disable cloud routing.
    model_router_primary_cloud: str = "gemini"
    model_router_secondary_cloud: str = ""
    # Privacy default: private documents and private-doc turns stay strictly local.
    allow_cloud_for_private_docs: bool = False
    cloud_request_timeout_seconds: float = 30.0
    ollama_request_timeout_seconds: float = 120.0
    # Conservative defaults: 2 cloud workers avoid free-tier burst spikes;
    # 1 local Ollama worker avoids KV-cache contention on a single host.
    cloud_max_concurrency: int = 2
    ollama_max_concurrency: int = 1

    # Phase 4 ingestion optimization parameters.
    # Cloud models safely inspect 8 x 4,000-char segments per call (~32k chars),
    # cutting a 286-page book from 241 calls down to 31 calls. Local Ollama
    # stays at 1 segment per call to guarantee zero context truncation.
    guardrail_cloud_segments_per_batch: int = 8
    guardrail_local_segments_per_batch: int = 1
    ingestion_embedding_batch_size: int = 128

    # Phase 5 durable ingestion staging directory (kept strictly outside the
    # MCP workspace so uploaded private files are never visible to OS tools).
    # Empty string defaults to `<os_temp>/ai_content_copilot_jobs`.
    ingestion_staging_dir: str = ""

    app_timezone: str = "UTC"

    # Maps SHA-256 API-key digests to server-controlled user IDs.
    # Retained as a legacy fallback while JWT auth is being rolled out.
    api_key_hashes: dict[str, str] = Field(default_factory=dict)

    # JWT signing secret. MUST be overridden in production with at least
    # 32 bytes of entropy (e.g., `python -c "import secrets; print(secrets.token_urlsafe(64))"`).
    # An empty default keeps existing tests and the mock-provider path
    # importable; the auth layer fails closed when it actually needs to sign.
    jwt_secret: str = ""

    # JWT issuer claim — identifies the token-issuing service.
    jwt_issuer: str = "ai-content-copilot"

    # JWT audience claim — identifies the intended recipient service.
    jwt_audience: str = "api"

    # Bootstrap credentials for the first administrator. Both are left
    # empty on purpose so a misconfigured deployment fails fast instead of
    # silently provisioning an account with a well-known default password.
    first_superuser_username: str = ""
    first_superuser_password: str = ""

    # Password reset policy (see app.auth.security for TTL constants).
    # Lockout after this many wrong security answers.
    password_reset_lockout_hours: int = 24

    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore",
    )

    @field_validator("api_key_hashes")
    @classmethod
    def validate_api_key_hashes(
        cls,
        value: dict[str, str],
    ) -> dict[str, str]:
        """Reject malformed API-key digests and unsafe user identifiers."""

        for digest, user_id in value.items():
            if not _SHA256_PATTERN.fullmatch(digest):
                raise ValueError(
                    "Every API key must be configured as a lowercase SHA-256 digest."
                )

            if not _USER_ID_PATTERN.fullmatch(user_id):
                raise ValueError(
                    "API key user IDs must contain 1-64 letters, digits, "
                    "underscores, or hyphens and must start with a letter or digit."
                )

        return value

    @field_validator("jwt_secret")
    @classmethod
    def validate_jwt_secret(cls, value: str) -> str:
        """Enforce minimum entropy only when a secret is actually provided.

        The empty string is tolerated so existing tests and local mocks
        can import `settings` without configuration; the auth layer is
        responsible for refusing to sign tokens when this is empty.
        """

        if value and len(value) < 32:
            raise ValueError(
                "JWT_SECRET must be at least 32 characters when provided."
            )
        return value

    @field_validator("first_superuser_username")
    @classmethod
    def validate_superuser_username(cls, value: str) -> str:
        """Ensure the bootstrap admin username matches the DB's VARCHAR(64)."""
        value = (value or "").strip()
        if value and not _USER_ID_PATTERN.fullmatch(value):
            raise ValueError(
                "FIRST_SUPERUSER_USERNAME must be 1-64 letters, digits, "
                "underscores, or hyphens and start with a letter or digit."
            )
        return value

    @field_validator("first_superuser_password")
    @classmethod
    def validate_superuser_password(cls, value: str) -> str:
        """Enforce the same minimum length used by hash_password()."""
        value = value or ""
        if value and len(value) < 8:
            raise ValueError(
                "FIRST_SUPERUSER_PASSWORD must be at least 8 characters when provided."
            )
        return value

    @field_validator("app_timezone")
    @classmethod
    def validate_app_timezone(cls, value: str) -> str:
        """Validate the configured IANA timezone."""
        try:
            ZoneInfo(value)
        except (ZoneInfoNotFoundError, ValueError):
            raise ValueError(
                f"Invalid IANA timezone: {value}"
            )
        return value

    @field_validator(
        "model_router_primary_cloud",
        "model_router_secondary_cloud",
    )
    @classmethod
    def validate_provider_name(cls, value: str) -> str:
        """Normalize and validate configured cloud provider identifiers."""
        normalized = (value or "").strip().lower()
        if normalized == "none":
            return ""
        if not _PROVIDER_NAME_PATTERN.fullmatch(normalized):
            raise ValueError(
                "Provider names may only contain lowercase letters, digits, "
                "underscores, or hyphens."
            )
        return normalized

    @field_validator(
        "cloud_request_timeout_seconds",
        "ollama_request_timeout_seconds",
    )
    @classmethod
    def validate_positive_timeout(cls, value: float) -> float:
        """Require strictly positive provider timeouts."""
        if value <= 0:
            raise ValueError("Provider timeout must be greater than zero.")
        return value

    @field_validator(
        "cloud_max_concurrency",
        "ollama_max_concurrency",
        "guardrail_cloud_segments_per_batch",
        "guardrail_local_segments_per_batch",
        "ingestion_embedding_batch_size",
    )
    @classmethod
    def validate_positive_int(cls, value: int) -> int:
        """Require strictly positive batch sizes and concurrency limits."""
        if value < 1:
            raise ValueError("Batch size and concurrency limits must be at least 1.")
        return value


settings = Settings()
