import re
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator


# Compiled once at import time; cheaper than recompiling per request.
_USERNAME_RE = re.compile(r"^[A-Za-z0-9_]+$")

# Shared length constraints for the security question and answer.
_SECURITY_QUESTION_MIN = 10
_SECURITY_QUESTION_MAX = 200
_SECURITY_ANSWER_MIN = 4
_SECURITY_ANSWER_MAX = 200


class UserRegisterRequest(BaseModel):
    """Schema for new user registration."""

    username: str = Field(
        ...,
        min_length=3,
        max_length=64,
        description="Unique username (3-64 chars, alphanumeric and underscores).",
    )
    email: str = Field(
        ...,
        max_length=255,
        pattern=r"^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$",
        description="Email address, used for admin contact only.",
    )
    password: str = Field(
        ...,
        min_length=8,
        max_length=128,
        description="Password (8-128 characters).",
    )
    # Security question and answer are optional to preserve backward
    # compatibility with tests that only exercise login/approval, but
    # when one is provided the other must be as well. Users who skip
    # both cannot use the self-service reset flow.
    security_question: str = Field(
        default="",
        max_length=_SECURITY_QUESTION_MAX,
        description="A question the user must answer to reset their password.",
    )
    security_answer: str = Field(
        default="",
        max_length=_SECURITY_ANSWER_MAX,
        description="The answer to the security question (stored hashed).",
    )

    @field_validator("username", mode="before")
    @classmethod
    def strip_username(cls, value):
        return value.strip() if isinstance(value, str) else value

    @field_validator("username")
    @classmethod
    def validate_username_charset(cls, value: str) -> str:
        if not _USERNAME_RE.fullmatch(value):
            raise ValueError(
                "Username can only contain letters, numbers, and underscores."
            )
        return value

    @field_validator("email", mode="before")
    @classmethod
    def strip_email(cls, value):
        return value.strip() if isinstance(value, str) else value

    @field_validator("security_question", "security_answer", mode="before")
    @classmethod
    def strip_security_fields(cls, value):
        return value.strip() if isinstance(value, str) else value

    @model_validator(mode="after")
    def validate_security_pair(self) -> "UserRegisterRequest":
        has_question = bool(self.security_question)
        has_answer = bool(self.security_answer)

        if has_question != has_answer:
            raise ValueError(
                "Provide both security_question and security_answer, or neither."
            )

        if has_question:
            if len(self.security_question) < _SECURITY_QUESTION_MIN:
                raise ValueError(
                    f"security_question must be at least "
                    f"{_SECURITY_QUESTION_MIN} characters."
                )
            if len(self.security_answer) < _SECURITY_ANSWER_MIN:
                raise ValueError(
                    f"security_answer must be at least "
                    f"{_SECURITY_ANSWER_MIN} characters."
                )
        return self


class UserLoginRequest(BaseModel):
    """Schema for logging in. Bounded to prevent oversized-payload DoS."""

    username: str = Field(..., min_length=1, max_length=64)
    password: str = Field(..., min_length=1, max_length=128)


class UserProfileResponse(BaseModel):
    """Public user profile. NEVER includes password_hash."""

    id: str
    username: str
    email: str
    role: Literal["admin", "user"]
    status: Literal["active", "pending", "suspended"]


class TokenResponse(BaseModel):
    """Token pair returned on login and refresh."""

    access_token: str
    token_type: str = "bearer"
    expires_in: int = 900
    refresh_token: str | None = None
    user: UserProfileResponse | None = None


class RefreshRequest(BaseModel):
    """Body for /auth/refresh and /auth/logout."""

    refresh_token: str = Field(..., min_length=1, max_length=200)


class ChangePasswordRequest(BaseModel):
    """Body for /auth/change-password."""

    current_password: str = Field(..., min_length=1, max_length=128)
    new_password: str = Field(..., min_length=8, max_length=128)


# ------------------------------------------------------------------ #
# Password reset flow (security question + admin approval)           #
# ------------------------------------------------------------------ #


class PasswordResetInitiateRequest(BaseModel):
    """Body for /auth/password-reset/initiate."""

    username: str = Field(..., min_length=1, max_length=64)


class PasswordResetInitiateResponse(BaseModel):
    """Response with the request id and the user's security question."""

    request_id: str
    security_question: str


class PasswordResetAnswerRequest(BaseModel):
    """Body for /auth/password-reset/answer."""

    request_id: str = Field(..., min_length=1, max_length=64)
    answer: str = Field(
        ...,
        min_length=1,
        max_length=_SECURITY_ANSWER_MAX,
    )


class PasswordResetAnswerResponse(BaseModel):
    """Response after a correct security answer."""

    status: Literal["pending_approval"]


class PasswordResetStatusResponse(BaseModel):
    """Response for polling /auth/password-reset/status/{request_id}."""

    status: Literal[
        "pending_question",
        "pending_approval",
        "approved",
        "consumed",
        "rejected",
        "expired",
    ]


class PasswordResetConfirmRequest(BaseModel):
    """Body for /auth/password-reset/confirm."""

    request_id: str = Field(..., min_length=1, max_length=64)
    new_password: str = Field(..., min_length=8, max_length=128)


class PasswordResetAdminListItem(BaseModel):
    """Admin view of a password reset request."""

    request_id: str
    user_id: str
    username: str
    email: str
    status: str
    attempts: int
    created_at: str
    expires_at: str

class ChangeUsernameRequest(BaseModel):
    """Body for /auth/change-username.

    The current password is required as proof of identity, so that a
    stolen access token cannot be used to rename the account and lock
    the legitimate user out. The new_username is validated with the
    same rules as registration.
    """

    new_username: str = Field(
        ...,
        min_length=3,
        max_length=64,
        description="New username (3-64 chars, alphanumeric and underscores).",
    )
    current_password: str = Field(..., min_length=1, max_length=128)

    @field_validator("new_username", mode="before")
    @classmethod
    def strip_new_username(cls, value):
        return value.strip() if isinstance(value, str) else value

    @field_validator("new_username")
    @classmethod
    def validate_username_charset(cls, value: str) -> str:
        if not _USERNAME_RE.fullmatch(value):
            raise ValueError(
                "Username can only contain letters, numbers, and underscores."
            )
        return value
