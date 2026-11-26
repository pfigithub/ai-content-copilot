import asyncio
import logging
import uuid
from datetime import datetime
from typing import Optional

from app.auth.repository import UserRecord, VALID_ROLES, VALID_STATUSES
from app.auth.security import hash_password
from app.config import settings


logger = logging.getLogger(__name__)


class InMemoryAuthRepository:
    """In-memory replacement for tests and offline local runs."""

    def __init__(self) -> None:
        self._users: dict[str, UserRecord] = {}
        self._lock = asyncio.Lock()

    async def setup(self) -> None:
        username = (settings.first_superuser_username or "").strip()
        password = settings.first_superuser_password or ""
        if not username or len(password) < 8:
            logger.info(
                "In-memory auth: skipping admin provisioning "
                "(FIRST_SUPERUSER_* not configured)."
            )
            return

        async with self._lock:
            for user in self._users.values():
                if user["username"] == username:
                    return
            user_id = str(uuid.uuid4())
            self._users[user_id] = {
                "id": user_id,
                "username": username,
                "email": f"{username}@local.invalid",
                "password_hash": hash_password(password),
                "security_question": "",
                "security_answer_hash": "",
                "password_reset_locked_until": None,
                "role": "admin",
                "status": "active",
            }

    async def get_user_by_username(self, username: str) -> Optional[UserRecord]:
        for user in self._users.values():
            if user["username"] == username:
                return dict(user)
        return None

    async def get_user_by_id(self, user_id: str) -> Optional[UserRecord]:
        user = self._users.get(user_id)
        return dict(user) if user else None

    async def get_user_by_email(self, email: str) -> Optional[UserRecord]:
        for user in self._users.values():
            if user["email"] == email:
                return dict(user)
        return None

    async def list_users(self, status: Optional[str] = None) -> list[UserRecord]:
        if status is not None and status not in VALID_STATUSES:
            raise ValueError(f"Invalid status filter: {status}")
        return [
            dict(u) for u in self._users.values()
            if status is None or u["status"] == status
        ]

    async def create_user(
        self,
        username: str,
        email: str,
        password_hash: str,
        security_question: str = "",
        security_answer_hash: str = "",
        role: str = "user",
        status: str = "pending",
    ) -> UserRecord:
        if role not in VALID_ROLES:
            raise ValueError(f"Invalid role: {role}")
        if status not in VALID_STATUSES:
            raise ValueError(f"Invalid status: {status}")

        async with self._lock:
            if any(u["username"] == username for u in self._users.values()):
                raise ValueError(f"Username '{username}' is already taken.")
            if any(u["email"] == email for u in self._users.values()):
                raise ValueError(f"Email '{email}' is already registered.")
            user_id = str(uuid.uuid4())
            self._users[user_id] = {
                "id": user_id,
                "username": username,
                "email": email,
                "password_hash": password_hash,
                "security_question": security_question,
                "security_answer_hash": security_answer_hash,
                "password_reset_locked_until": None,
                "role": role,
                "status": status,
            }
            return dict(self._users[user_id])

    async def update_password(
        self, user_id: str, new_password_hash: str
    ) -> bool:
        async with self._lock:
            if user_id not in self._users:
                return False
            self._users[user_id]["password_hash"] = new_password_hash
            return True

    async def update_username(self, user_id: str, new_username: str) -> bool:
        """Update a user's username (case-sensitive uniqueness, like Postgres)."""
        if not new_username or not new_username.strip():
            raise ValueError("new_username cannot be empty.")

        async with self._lock:
            if user_id not in self._users:
                return False
            # Enforce uniqueness among all other users. Skipping the
            # caller's own row allows case-only renames (e.g. "Alice"
            # -> "ALICE") only if no other user has the target name.
            for uid, other in self._users.items():
                if uid != user_id and other["username"] == new_username:
                    raise ValueError(
                        f"Username '{new_username}' is already taken."
                    )
            self._users[user_id]["username"] = new_username
            return True


    async def update_user_status(self, user_id: str, status: str) -> bool:
        if status not in VALID_STATUSES:
            raise ValueError(f"Invalid status: {status}")
        async with self._lock:
            if user_id not in self._users:
                return False
            self._users[user_id]["status"] = status
            return True

    async def set_password_reset_lock(
        self, user_id: str, lock_until: Optional[datetime]
    ) -> bool:
        async with self._lock:
            if user_id not in self._users:
                return False
            self._users[user_id]["password_reset_locked_until"] = lock_until
            return True

    async def delete_user(self, user_id: str) -> bool:
        async with self._lock:
            return self._users.pop(user_id, None) is not None