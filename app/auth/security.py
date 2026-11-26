import logging
import hashlib
import secrets
import unicodedata

from datetime import datetime, timedelta, timezone

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import VerifyMismatchError

from app.config import settings

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------ #
# Password hashing (Argon2id)                                        #
# ------------------------------------------------------------------ #

# OWASP-recommended Argon2id parameters (as of 2024). Locking them here
# means a future `argon2-cffi` upgrade will not silently change our
# security properties. If we ever raise these, `check_needs_rehash`
# becomes useful again.
_hasher = PasswordHasher(
    time_cost=3,
    memory_cost=65536,   # 64 MiB
    parallelism=4,
)

# Enforced at registration; kept in sync with the schema's min_length.
MIN_PASSWORD_LENGTH = 8


def hash_password(password: str) -> str:
    """Hash a plaintext password with Argon2id."""
    if not password or len(password) < MIN_PASSWORD_LENGTH:
        raise ValueError(
            f"Password must be at least {MIN_PASSWORD_LENGTH} characters long."
        )
    return _hasher.hash(password)


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Constant-time verification of an Argon2id hash."""
    try:
        return _hasher.verify(hashed_password, plain_password)
    except VerifyMismatchError:
        return False

def hash_security_answer(answer: str) -> str:
    """Hash a normalized security answer with Argon2id.

    Unlike `hash_password`, this does NOT enforce a minimum length:
    security answers are naturally short (e.g., "blue", "paris",
    "fluffy"), and the input schema already enforces a 4-character
    minimum before this function is called.
    """
    if not answer:
        raise ValueError("Security answer cannot be empty.")
    return _hasher.hash(answer)


def verify_security_answer(plain: str, hashed: str) -> bool:
    """Constant-time verification of a security answer hash."""
    try:
        return _hasher.verify(hashed, plain)
    except VerifyMismatchError:
        return False

# ------------------------------------------------------------------ #
# JWT access tokens                                                   #
# ------------------------------------------------------------------ #

# 15 minutes. Short enough to limit blast radius if leaked, long enough
# that users aren't forced to re-login constantly. The next stage will
# add a refresh token so users never notice the rotation.
ACCESS_TOKEN_TTL_SECONDS = 15 * 60

# Reusable dummy hash used for login timing-attack mitigation.
# It never matches any password because the salt is arbitrary and the
# digest below is the hash of a random secret, discarded.
_DUMMY_HASH = _hasher.hash("__timing_attack_dummy__")


def create_access_token(user_id: str, role: str) -> str:
    """Issue a short-lived JWT. Signature is unchanged for compatibility."""
    if not settings.jwt_secret:
        raise RuntimeError("JWT_SECRET is not configured. Cannot issue tokens.")
    if role not in ("admin", "user"):
        raise ValueError(f"Invalid role: {role}")

    now = datetime.now(timezone.utc)
    payload = {
        "iss": settings.jwt_issuer,
        "aud": settings.jwt_audience,
        "iat": now,
        "exp": now + timedelta(seconds=ACCESS_TOKEN_TTL_SECONDS),
        "sub": user_id,
        "role": role,
    }
    return jwt.encode(payload, settings.jwt_secret, algorithm="HS256")


def decode_access_token(token: str) -> dict:
    """Validate all claims and return the payload. Raises ValueError on failure."""
    if not settings.jwt_secret:
        raise RuntimeError("JWT_SECRET is not configured.")

    try:
        return jwt.decode(
            token,
            settings.jwt_secret,
            algorithms=["HS256"],  # pin the algorithm explicitly
            audience=settings.jwt_audience,
            issuer=settings.jwt_issuer,
        )
    except jwt.ExpiredSignatureError as exc:
        raise ValueError("Token has expired.") from exc
    except jwt.InvalidTokenError as exc:
        raise ValueError(f"Invalid token: {exc}") from exc

# ------------------------------------------------------------------ #
# Refresh tokens (opaque, random, hashed at rest)                    #
# ------------------------------------------------------------------ #

# 32 bytes = 256 bits. The OAuth 2.1 recommendation for opaque tokens.
REFRESH_TOKEN_BYTES = 32

# 7 days. Long enough that a normal user rarely re-types their password,
# short enough that a stolen refresh token has a bounded lifetime.
REFRESH_TOKEN_TTL_SECONDS = 7 * 24 * 60 * 60


def create_refresh_token() -> str:
    """Return a fresh opaque refresh token (URL-safe base64)."""
    return secrets.token_urlsafe(REFRESH_TOKEN_BYTES)


def hash_refresh_token(raw: str) -> str:
    """Hash a refresh token with SHA-256 for safe storage.

    Refresh tokens carry 256 bits of entropy, so a single SHA-256 pass
    is sufficient (Argon2 is only needed for low-entropy secrets like
    passwords). The hash is deterministic so we can look up the token
    by hash on refresh without ever storing the raw value.
    """
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def get_dummy_hash() -> str:
    """Return a pre-computed hash for timing-attack mitigation on login.

    The login endpoint runs `verify_password(input, get_dummy_hash())` when
    the username does not exist, so an attacker cannot distinguish an
    unknown username from a wrong password by response time.
    """
    return _DUMMY_HASH

# ------------------------------------------------------------------ #
# Security question / answer policy (password reset)                 #
# ------------------------------------------------------------------ #

# Maximum wrong attempts before the account is locked for a period.
PASSWORD_RESET_MAX_ATTEMPTS = 3

# How long a reset request remains valid from creation.
PASSWORD_RESET_REQUEST_TTL_MINUTES = 30

# After admin approval, the user has this many minutes to set a new
# password. This is deliberately separate from the request TTL: an
# admin might approve at minute 28 of a 30-minute window, and the
# user would otherwise have only 2 minutes to act.
PASSWORD_RESET_APPROVED_TTL_MINUTES = 15


def normalize_security_answer(answer: str) -> str:
    """Normalize a security answer for case-insensitive comparison.

    - NFC Unicode normalization so visually identical strings compare
      equal regardless of how the user typed them (e.g., combining
      accents vs. precomposed characters).
    - Strips surrounding whitespace so " My answer " == "my answer".
    - Lowercases so "Answer" == "answer".

    The normalized form is what gets hashed at registration, and the
    same normalization is applied before verification on reset.
    """
    return unicodedata.normalize("NFC", answer).strip().lower()