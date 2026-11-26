import logging
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends, HTTPException, status

from app.auth.dependencies import (
    get_auth_repository,
    get_current_user_record,
    get_password_reset_request_repository,
    get_refresh_token_repository,
    require_admin,
)
from app.auth.password_reset_request_repository import (
    PasswordResetRequestRepository,
)
from app.auth.refresh_repository import RotationStatus
from app.auth.repository import AuthRepository, UserRecord
from app.auth.security import (
    ACCESS_TOKEN_TTL_SECONDS,
    PASSWORD_RESET_MAX_ATTEMPTS,
    PASSWORD_RESET_REQUEST_TTL_MINUTES,
    PASSWORD_RESET_APPROVED_TTL_MINUTES,
    REFRESH_TOKEN_TTL_SECONDS,
    create_access_token,
    create_refresh_token,
    get_dummy_hash,
    hash_password,
    hash_refresh_token,
    hash_security_answer,
    normalize_security_answer,
    verify_password,
    verify_security_answer,
)
from app.config import settings
from app.models.auth_schemas import (
    ChangePasswordRequest,
    ChangeUsernameRequest,
    PasswordResetAdminListItem,
    PasswordResetAnswerRequest,
    PasswordResetAnswerResponse,
    PasswordResetConfirmRequest,
    PasswordResetInitiateRequest,
    PasswordResetInitiateResponse,
    PasswordResetStatusResponse,
    RefreshRequest,
    TokenResponse,
    UserLoginRequest,
    UserProfileResponse,
    UserRegisterRequest,
)


logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/auth", tags=["Authentication"])


def _to_profile(user: UserRecord) -> UserProfileResponse:
    """Convert an internal record into a public profile."""
    return UserProfileResponse(
        id=user["id"],
        username=user["username"],
        email=user["email"],
        role=user["role"],
        status=user["status"],
    )


async def _issue_token_pair(
    user: UserRecord,
    refresh_repo,
    family_id: str | None = None,
) -> TokenResponse:
    """Create and persist a fresh access + refresh token pair."""
    raw_refresh = create_refresh_token()
    refresh_hash = hash_refresh_token(raw_refresh)
    expires_at = datetime.now(timezone.utc) + timedelta(
        seconds=REFRESH_TOKEN_TTL_SECONDS
    )

    await refresh_repo.insert_session(
        user_id=user["id"],
        token_hash=refresh_hash,
        expires_at=expires_at,
        family_id=family_id,
    )

    access_token = create_access_token(
        user_id=user["id"],
        role=user["role"],
    )

    return TokenResponse(
        access_token=access_token,
        refresh_token=raw_refresh,
        expires_in=ACCESS_TOKEN_TTL_SECONDS,
        user=_to_profile(user),
    )


# ---------------------------------------------------------------- #
# Public endpoints                                                 #
# ---------------------------------------------------------------- #


@router.post(
    "/register",
    response_model=UserProfileResponse,
    status_code=status.HTTP_201_CREATED,
)
async def register_user(
    request: UserRegisterRequest,
    repo: AuthRepository = Depends(get_auth_repository),
) -> UserProfileResponse:
    """Register a new user in 'pending' state awaiting admin approval."""
    existing = await repo.get_user_by_username(request.username)
    if existing:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Username is already taken.",
        )

    existing_email = await repo.get_user_by_email(request.email)
    if existing_email:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Email is already registered.",
        )

    hashed = hash_password(request.password)

    # Hash the security answer only if one was provided.
    answer_hash = ""
    if request.security_answer:
        answer_hash = hash_security_answer(
            normalize_security_answer(request.security_answer)
        )

    try:
        new_user = await repo.create_user(
            username=request.username,
            email=request.email,
            password_hash=hashed,
            security_question=request.security_question,
            security_answer_hash=answer_hash,
            role="user",
            status="pending",
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Username or email is already taken.",
        ) from exc

    return _to_profile(new_user)


@router.post("/login", response_model=TokenResponse)
async def login_user(
    request: UserLoginRequest,
    repo: AuthRepository = Depends(get_auth_repository),
    refresh_repo=Depends(get_refresh_token_repository),
) -> TokenResponse:
    """Authenticate and issue an access + refresh token pair."""
    user = await repo.get_user_by_username(request.username)

    hash_to_check = user["password_hash"] if user else get_dummy_hash()
    password_ok = verify_password(request.password, hash_to_check)

    if not user or not password_ok:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password.",
        )

    if user["status"] == "pending":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Account is pending admin approval.",
        )
    if user["status"] != "active":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Account is {user['status']}.",
        )

    try:
        return await _issue_token_pair(user, refresh_repo)
    except Exception:
        logger.exception(
            "Failed to persist refresh session for user %s",
            user["username"],
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not create session. Please try again.",
        )


@router.post("/refresh", response_model=TokenResponse)
async def refresh_token_pair(
    request: RefreshRequest,
    user_repo: AuthRepository = Depends(get_auth_repository),
    refresh_repo=Depends(get_refresh_token_repository),
) -> TokenResponse:
    """Rotate a refresh token and return a new access/refresh pair."""
    old_hash = hash_refresh_token(request.refresh_token)
    new_raw = create_refresh_token()
    new_hash = hash_refresh_token(new_raw)
    new_expires_at = datetime.now(timezone.utc) + timedelta(
        seconds=REFRESH_TOKEN_TTL_SECONDS
    )

    result = await refresh_repo.rotate(old_hash, new_hash, new_expires_at)

    if result.status != RotationStatus.OK:
        if result.status == RotationStatus.REUSE_DETECTED:
            logger.warning(
                "Refresh token reuse detected at endpoint; family revoked."
            )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired refresh token. Please log in again.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    user = await user_repo.get_user_by_id(result.new_record.user_id)

    if user is None or user["status"] != "active":
        await refresh_repo.revoke_session(new_hash)
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Account is no longer active.",
        )

    new_access = create_access_token(
        user_id=user["id"],
        role=user["role"],
    )

    return TokenResponse(
        access_token=new_access,
        refresh_token=new_raw,
        expires_in=ACCESS_TOKEN_TTL_SECONDS,
        user=_to_profile(user),
    )


@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT)
async def logout_session(
    request: RefreshRequest,
    refresh_repo=Depends(get_refresh_token_repository),
) -> None:
    """Revoke the supplied refresh token. Always returns 204."""
    token_hash = hash_refresh_token(request.refresh_token)
    await refresh_repo.revoke_session(token_hash)


# ---------------------------------------------------------------- #
# Password reset (security question + admin approval)              #
# ---------------------------------------------------------------- #


@router.post(
    "/password-reset/initiate",
    response_model=PasswordResetInitiateResponse,
)
async def initiate_password_reset(
    request: PasswordResetInitiateRequest,
    user_repo: AuthRepository = Depends(get_auth_repository),
    reset_repo: PasswordResetRequestRepository = Depends(
        get_password_reset_request_repository
    ),
) -> PasswordResetInitiateResponse:
    """Create a password reset request and reveal the security question.

    Returns 404 when the username is unknown, 429 when the account is
    locked out, and 400 when no security question has been configured.
    """
    user = await user_repo.get_user_by_username(request.username)

    if user is None or user["status"] != "active":
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No active account with that username.",
        )

    now = datetime.now(timezone.utc)
    locked_until = user["password_reset_locked_until"]
    if locked_until is not None and locked_until > now:
        retry_after = int((locked_until - now).total_seconds())
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Too many failed attempts. Try again later.",
            headers={"Retry-After": str(retry_after)},
        )

    if not user["security_question"] or not user["security_answer_hash"]:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                "No security question is configured for this account. "
                "Contact an administrator."
            ),
        )

    # Expire any prior active request so only one is live at a time.
    await reset_repo.expire_active_for_user(user["id"])

    record = await reset_repo.create(
        user_id=user["id"],
        ttl_minutes=PASSWORD_RESET_REQUEST_TTL_MINUTES,
    )

    # In-memory test repository needs user info for the admin listing.
    register_info = getattr(reset_repo, "register_user_info", None)
    if register_info is not None:
        register_info(user["id"], user["username"], user["email"])

    return PasswordResetInitiateResponse(
        request_id=record.id,
        security_question=user["security_question"],
    )


@router.post(
    "/password-reset/answer",
    response_model=PasswordResetAnswerResponse,
)
async def answer_security_question(
    request: PasswordResetAnswerRequest,
    user_repo: AuthRepository = Depends(get_auth_repository),
    reset_repo: PasswordResetRequestRepository = Depends(
        get_password_reset_request_repository
    ),
) -> PasswordResetAnswerResponse:
    """Verify the user's security answer.

    On the third wrong answer, the account is locked for
    settings.password_reset_lockout_hours, and the request is expired.
    """
    record = await reset_repo.get(request.request_id)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Reset request not found.",
        )

    if record.status != "pending_question":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Reset request is not accepting answers.",
        )

    now = datetime.now(timezone.utc)
    if record.expires_at <= now:
        await reset_repo.update_status(record.id, "expired")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Reset request has expired.",
        )

    user = await user_repo.get_user_by_id(record.user_id)
    if user is None or user["status"] != "active":
        await reset_repo.update_status(record.id, "expired")
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Account is not active.",
        )

    normalized = normalize_security_answer(request.answer)
    if not verify_security_answer(normalized, user["security_answer_hash"]):
        attempts = await reset_repo.increment_attempts(record.id)

        if attempts >= PASSWORD_RESET_MAX_ATTEMPTS:
            lock_until = now + timedelta(
                hours=settings.password_reset_lockout_hours
            )
            await user_repo.set_password_reset_lock(user["id"], lock_until)
            await reset_repo.update_status(record.id, "expired")
            logger.warning(
                "Password reset locked out for user %s after %d attempts",
                user["username"],
                attempts,
            )
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=(
                    "Too many failed attempts. "
                    "Account locked for "
                    f"{settings.password_reset_lockout_hours} hours."
                ),
            )

        remaining = PASSWORD_RESET_MAX_ATTEMPTS - attempts
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Incorrect answer. {remaining} attempt(s) remaining.",
        )

    # Correct answer: move to admin approval queue.
    await reset_repo.update_status(record.id, "pending_approval")
    return PasswordResetAnswerResponse(status="pending_approval")


@router.get(
    "/password-reset/status/{request_id}",
    response_model=PasswordResetStatusResponse,
)
async def get_password_reset_status(
    request_id: str,
    reset_repo: PasswordResetRequestRepository = Depends(
        get_password_reset_request_repository
    ),
) -> PasswordResetStatusResponse:
    """Poll the status of a reset request (used by the frontend)."""
    record = await reset_repo.get(request_id)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Reset request not found.",
        )

    now = datetime.now(timezone.utc)
    if record.expires_at <= now and record.status in (
        "pending_question",
        "pending_approval",
    ):
        await reset_repo.update_status(record.id, "expired")
        return PasswordResetStatusResponse(status="expired")

    return PasswordResetStatusResponse(status=record.status)


@router.post(
    "/password-reset/confirm",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def confirm_password_reset(
    request: PasswordResetConfirmRequest,
    user_repo: AuthRepository = Depends(get_auth_repository),
    reset_repo: PasswordResetRequestRepository = Depends(
        get_password_reset_request_repository
    ),
    refresh_repo=Depends(get_refresh_token_repository),
) -> None:
    """Set a new password after an admin has approved the request."""
    record = await reset_repo.get(request.request_id)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Reset request not found.",
        )

    if record.status != "approved":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Reset request has not been approved.",
        )

    now = datetime.now(timezone.utc)
    if record.expires_at <= now:
        await reset_repo.update_status(record.id, "expired")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Reset request has expired.",
        )

    user = await user_repo.get_user_by_id(record.user_id)
    if user is None or user["status"] != "active":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Account is not active.",
        )

    if verify_password(request.new_password, user["password_hash"]):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="New password must be different from the current one.",
        )

    new_hash = hash_password(request.new_password)
    updated = await user_repo.update_password(user["id"], new_hash)
    if not updated:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Account no longer exists.",
        )

    await reset_repo.update_status(record.id, "consumed")
    # Clear any leftover lockout (a successful reset means the user is
    # back in control of the account).
    await user_repo.set_password_reset_lock(user["id"], None)

    revoked = await refresh_repo.revoke_all_for_user(user["id"])
    logger.info(
        "Password reset completed for user %s (revoked %d sessions)",
        user["username"],
        revoked,
    )


# ---------------------------------------------------------------- #
# Change password (authenticated)                                  #
# ---------------------------------------------------------------- #


@router.post(
    "/change-password",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def change_password(
    request: ChangePasswordRequest,
    user: UserRecord = Depends(get_current_user_record),
    user_repo: AuthRepository = Depends(get_auth_repository),
    refresh_repo=Depends(get_refresh_token_repository),
) -> None:
    """Change the caller's password after verifying the current one."""
    if not verify_password(request.current_password, user["password_hash"]):
        logger.warning(
            "Failed password change attempt for user %s",
            user["username"],
        )
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Current password is incorrect.",
        )

    if request.current_password == request.new_password:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="New password must be different from the current one.",
        )

    new_hash = hash_password(request.new_password)
    updated = await user_repo.update_password(user["id"], new_hash)
    if not updated:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Account no longer exists.",
        )

    revoked = await refresh_repo.revoke_all_for_user(user["id"])
    logger.info(
        "Password changed for user %s (revoked %d refresh sessions)",
        user["username"],
        revoked,
    )


@router.post(
    "/change-username",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def change_username(
    request: ChangeUsernameRequest,
    user: UserRecord = Depends(get_current_user_record),
    user_repo: AuthRepository = Depends(get_auth_repository),
    refresh_repo=Depends(get_refresh_token_repository),
) -> None:
    """Change the caller's username after verifying the current password.

    Steps are ordered so that a stolen access token cannot be used to
    rename the account and lock the legitimate user out:

      1. Verify the current password (400 on mismatch). This is the
         critical defence: a token alone is not sufficient.
      2. Reject a no-op change (422) to prevent confusion and to avoid
         pointless session revocation.
      3. Attempt the update. A duplicate username surfaces as 409.
      4. Revoke every refresh session (OWASP ASVS 2.5.5): the user must
         log in again with the new username on every device.

    The current access token remains valid until it expires (≤15 min),
    which is acceptable because JWTs are stateless and the exposure is
    bounded; a blocklist would complicate every protected endpoint.
    """
    # 1. Proof of identity.
    if not verify_password(request.current_password, user["password_hash"]):
        logger.warning(
            "Failed username change attempt for user %s",
            user["username"],
        )
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Current password is incorrect.",
        )

    # 2. No-op guard.
    if request.new_username == user["username"]:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="New username must be different from the current one.",
        )

    # 3. Update the row.
    try:
        updated = await user_repo.update_username(
            user["id"], request.new_username
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="That username is already taken.",
        ) from exc

    if not updated:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Account no longer exists.",
        )

    # 4. Revoke every refresh session so all devices must log in again.
    revoked = await refresh_repo.revoke_all_for_user(user["id"])

    logger.info(
        "Username changed: %s -> %s (revoked %d sessions)",
        user["username"],
        request.new_username,
        revoked,
    )


@router.get("/me", response_model=UserProfileResponse)
async def read_current_user(
    user: UserRecord = Depends(get_current_user_record),
) -> UserProfileResponse:
    """Return the currently authenticated user's profile."""
    return _to_profile(user)


# ---------------------------------------------------------------- #
# Admin-only endpoints                                             #
# ---------------------------------------------------------------- #


@router.get(
    "/admin/users",
    response_model=list[UserProfileResponse],
)
async def list_users(
    status_filter: str | None = None,
    repo: AuthRepository = Depends(get_auth_repository),
    _admin: UserRecord = Depends(require_admin),
) -> list[UserProfileResponse]:
    """List users, optionally filtered by status."""
    try:
        users = await repo.list_users(status=status_filter)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc

    return [_to_profile(u) for u in users]


@router.get(
    "/admin/password-resets",
    response_model=list[PasswordResetAdminListItem],
)
async def list_password_reset_requests(
    status_filter: str = "pending_approval",
    reset_repo: PasswordResetRequestRepository = Depends(
        get_password_reset_request_repository
    ),
    _admin: UserRecord = Depends(require_admin),
) -> list[PasswordResetAdminListItem]:
    """List password reset requests, filtered by status."""
    try:
        rows = await reset_repo.list_with_user(status_filter)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc

    return [
        PasswordResetAdminListItem(
            request_id=row.request.id,
            user_id=row.request.user_id,
            username=row.username,
            email=row.email,
            status=row.request.status,
            attempts=row.request.attempts,
            created_at=row.request.created_at.isoformat(),
            expires_at=row.request.expires_at.isoformat(),
        )
        for row in rows
    ]


@router.post(
    "/admin/password-resets/{request_id}/approve",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def approve_password_reset(
    request_id: str,
    reset_repo: PasswordResetRequestRepository = Depends(
        get_password_reset_request_repository
    ),
    _admin: UserRecord = Depends(require_admin),
) -> None:
    """Approve a password reset request, allowing the user to set a new password."""
    record = await reset_repo.get(request_id)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Reset request not found.",
        )

    if record.status != "pending_approval":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Request is in status '{record.status}', not pending_approval.",
        )

    # Extend the expiry window so the user has a fresh 15 minutes to
    # complete the reset after approval. Without this, a late approval
    # would leave almost no time for the user to act.
    new_expires = datetime.now(timezone.utc) + timedelta(
        minutes=PASSWORD_RESET_APPROVED_TTL_MINUTES
    )
    await reset_repo.extend_expiry(request_id, new_expires)
    await reset_repo.update_status(request_id, "approved")

    logger.info(
        "Admin %s approved password reset request %s "
        "(expires at %s)",
        _admin["username"],
        request_id,
        new_expires.isoformat(),
    )


@router.post(
    "/admin/password-resets/{request_id}/reject",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def reject_password_reset(
    request_id: str,
    reset_repo: PasswordResetRequestRepository = Depends(
        get_password_reset_request_repository
    ),
    _admin: UserRecord = Depends(require_admin),
) -> None:
    """Reject a password reset request."""
    record = await reset_repo.get(request_id)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Reset request not found.",
        )

    if record.status != "pending_approval":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Request is in status '{record.status}', not pending_approval.",
        )

    await reset_repo.update_status(request_id, "rejected")
    logger.info(
        "Admin %s rejected password reset request %s",
        _admin["username"],
        request_id,
    )


@router.post(
    "/admin/users/{user_id}/approve",
    response_model=UserProfileResponse,
)
async def approve_user(
    user_id: str,
    repo: AuthRepository = Depends(get_auth_repository),
    _admin: UserRecord = Depends(require_admin),
) -> UserProfileResponse:
    """Activate a pending account."""
    target = await repo.get_user_by_id(user_id)
    if target is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User not found.",
        )

    await repo.update_user_status(user_id, "active")
    updated = await repo.get_user_by_id(user_id)
    if updated is None:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="User disappeared after approval.",
        )

    logger.info(
        "Admin %s approved user %s",
        _admin["username"], target["username"],
    )
    return _to_profile(updated)


@router.post(
    "/admin/users/{user_id}/suspend",
    response_model=UserProfileResponse,
)
async def suspend_user(
    user_id: str,
    repo: AuthRepository = Depends(get_auth_repository),
    admin: UserRecord = Depends(require_admin),
) -> UserProfileResponse:
    """Suspend an active account."""
    if user_id == admin["id"]:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Cannot suspend your own account.",
        )

    target = await repo.get_user_by_id(user_id)
    if target is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User not found.",
        )

    await repo.update_user_status(user_id, "suspended")
    updated = await repo.get_user_by_id(user_id)
    if updated is None:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="User disappeared after suspension.",
        )

    logger.info(
        "Admin %s suspended user %s",
        admin["username"], target["username"],
    )
    return _to_profile(updated)


@router.delete(
    "/admin/users/{user_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def delete_user(
    user_id: str,
    repo: AuthRepository = Depends(get_auth_repository),
    admin: UserRecord = Depends(require_admin),
) -> None:
    """Permanently delete an account. Cannot delete yourself."""
    if user_id == admin["id"]:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Cannot delete your own account.",
        )

    target = await repo.get_user_by_id(user_id)
    if target is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User not found.",
        )

    await repo.delete_user(user_id)
    logger.info(
        "Admin %s deleted user %s",
        admin["username"], target["username"],
    )