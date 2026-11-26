import logging
import uuid
from datetime import datetime
from typing import Optional, TypedDict

from psycopg_pool import AsyncConnectionPool

from app.auth.security import hash_password
from app.config import settings


logger = logging.getLogger(__name__)


VALID_ROLES = {"admin", "user"}
VALID_STATUSES = {"active", "pending", "suspended"}


class UserRecord(TypedDict):
    id: str
    username: str
    email: str
    password_hash: str
    security_question: str
    security_answer_hash: str
    password_reset_locked_until: Optional[datetime]
    role: str
    status: str


class AuthRepository:
    """Persistent user storage backed by PostgreSQL."""

    def __init__(self, pool: AsyncConnectionPool):
        self.pool = pool

    async def setup(self) -> None:
        """Create the users table and provision the root admin if absent."""
        async with self.pool.connection() as connection:
            await connection.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id UUID PRIMARY KEY,
                    username VARCHAR(64) UNIQUE NOT NULL,
                    email VARCHAR(255) UNIQUE NOT NULL,
                    password_hash VARCHAR(255) NOT NULL,
                    security_question TEXT NOT NULL DEFAULT '',
                    security_answer_hash TEXT NOT NULL DEFAULT '',
                    password_reset_locked_until TIMESTAMPTZ,
                    role VARCHAR(20) NOT NULL CHECK (role IN ('admin', 'user')),
                    status VARCHAR(20) NOT NULL
                        CHECK (status IN ('active', 'pending', 'suspended')),
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                )
                """
            )
            # Idempotent migration for existing installs that predate the
            # email / security columns. Each ALTER uses IF NOT EXISTS.
            for ddl in (
                "ALTER TABLE users ADD COLUMN IF NOT EXISTS "
                "email VARCHAR(255)",
                "ALTER TABLE users ADD COLUMN IF NOT EXISTS "
                "security_question TEXT NOT NULL DEFAULT ''",
                "ALTER TABLE users ADD COLUMN IF NOT EXISTS "
                "security_answer_hash TEXT NOT NULL DEFAULT ''",
                "ALTER TABLE users ADD COLUMN IF NOT EXISTS "
                "password_reset_locked_until TIMESTAMPTZ",
            ):
                await connection.execute(ddl)

            # Backfill missing emails on legacy rows so the NOT NULL
            # constraint (if already applied) does not fail startup.
            await connection.execute(
                """
                UPDATE users
                SET email = username || '@local.invalid'
                WHERE email IS NULL OR email = ''
                """
            )
            await self._provision_root_admin(connection)

    async def _provision_root_admin(self, connection) -> None:
        """Idempotent, race-safe admin bootstrap."""
        username = (settings.first_superuser_username or "").strip()
        password = settings.first_superuser_password or ""

        if not username:
            raise RuntimeError(
                "FIRST_SUPERUSER_USERNAME is empty. "
                "Set it in .env before starting the application."
            )
        if len(password) < 8:
            raise RuntimeError(
                "FIRST_SUPERUSER_PASSWORD must be at least 8 characters."
            )

        await connection.execute(
            """
            INSERT INTO users (
                id, username, email, password_hash,
                security_question, security_answer_hash,
                role, status
            )
            VALUES (%s, %s, %s, %s, '', '', 'admin', 'active')
            ON CONFLICT (username) DO NOTHING
            """,
            (
                str(uuid.uuid4()),
                username,
                f"{username}@local.invalid",
                hash_password(password),
            ),
        )
        logger.info("Root admin '%s' ensured.", username)

    # -------------------------------------------------------------- #
    # Reads                                                          #
    # -------------------------------------------------------------- #

    _SELECT_FIELDS = (
        "id, username, email, password_hash, "
        "security_question, security_answer_hash, "
        "password_reset_locked_until, role, status"
    )

    async def get_user_by_username(self, username: str) -> Optional[UserRecord]:
        async with self.pool.connection() as connection:
            cursor = await connection.execute(
                f"SELECT {self._SELECT_FIELDS} FROM users WHERE username = %s",
                (username,),
            )
            row = await cursor.fetchone()
            return self._row_to_record(row) if row else None

    async def get_user_by_id(self, user_id: str) -> Optional[UserRecord]:
        async with self.pool.connection() as connection:
            cursor = await connection.execute(
                f"SELECT {self._SELECT_FIELDS} FROM users WHERE id = %s",
                (user_id,),
            )
            row = await cursor.fetchone()
            return self._row_to_record(row) if row else None

    async def get_user_by_email(self, email: str) -> Optional[UserRecord]:
        async with self.pool.connection() as connection:
            cursor = await connection.execute(
                f"SELECT {self._SELECT_FIELDS} FROM users WHERE email = %s",
                (email,),
            )
            row = await cursor.fetchone()
            return self._row_to_record(row) if row else None

    async def list_users(self, status: Optional[str] = None) -> list[UserRecord]:
        if status is not None and status not in VALID_STATUSES:
            raise ValueError(f"Invalid status filter: {status}")

        async with self.pool.connection() as connection:
            if status is None:
                cursor = await connection.execute(
                    f"SELECT {self._SELECT_FIELDS} FROM users "
                    "ORDER BY created_at"
                )
            else:
                cursor = await connection.execute(
                    f"SELECT {self._SELECT_FIELDS} FROM users "
                    "WHERE status = %s ORDER BY created_at",
                    (status,),
                )
            rows = await cursor.fetchall()
            return [self._row_to_record(row) for row in rows]

    # -------------------------------------------------------------- #
    # Writes                                                         #
    # -------------------------------------------------------------- #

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

        user_id = str(uuid.uuid4())
        async with self.pool.connection() as connection:
            try:
                await connection.execute(
                    """
                    INSERT INTO users (
                        id, username, email, password_hash,
                        security_question, security_answer_hash,
                        role, status
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        user_id, username, email, password_hash,
                        security_question, security_answer_hash,
                        role, status,
                    ),
                )
            except Exception as exc:
                raise ValueError(f"Could not create user: {exc}") from exc

        record = await self.get_user_by_username(username)
        if record is None:
            raise RuntimeError("User vanished immediately after creation.")
        return record

    async def update_password(
        self, user_id: str, new_password_hash: str
    ) -> bool:
        async with self.pool.connection() as connection:
            cursor = await connection.execute(
                "UPDATE users SET password_hash = %s WHERE id = %s",
                (new_password_hash, user_id),
            )
            return cursor.rowcount > 0

    async def update_username(self, user_id: str, new_username: str) -> bool:
        """Update a user's username.

        Raises:
            ValueError: when the username is empty, or when it collides
                with an existing username (unique constraint violation).
        Returns:
            True if the row was updated, False if the user_id did not exist.
        """
        if not new_username or not new_username.strip():
            raise ValueError("new_username cannot be empty.")

        async with self.pool.connection() as connection:
            try:
                cursor = await connection.execute(
                    "UPDATE users SET username = %s WHERE id = %s",
                    (new_username, user_id),
                )
            except Exception as exc:
                # psycopg raises UniqueViolation on duplicate username.
                # Surface it as ValueError so callers can map to 409.
                raise ValueError(
                    f"Could not update username: {exc}"
                ) from exc
            return cursor.rowcount > 0


    async def update_user_status(self, user_id: str, status: str) -> bool:
        if status not in VALID_STATUSES:
            raise ValueError(f"Invalid status: {status}")
        async with self.pool.connection() as connection:
            cursor = await connection.execute(
                "UPDATE users SET status = %s WHERE id = %s",
                (status, user_id),
            )
            return cursor.rowcount > 0

    async def set_password_reset_lock(
        self,
        user_id: str,
        lock_until: Optional[datetime],
    ) -> bool:
        """Set or clear the password-reset lockout timestamp."""
        async with self.pool.connection() as connection:
            cursor = await connection.execute(
                "UPDATE users SET password_reset_locked_until = %s "
                "WHERE id = %s",
                (lock_until, user_id),
            )
            return cursor.rowcount > 0

    async def delete_user(self, user_id: str) -> bool:
        async with self.pool.connection() as connection:
            cursor = await connection.execute(
                "DELETE FROM users WHERE id = %s",
                (user_id,),
            )
            return cursor.rowcount > 0

    @staticmethod
    def _row_to_record(row: tuple) -> UserRecord:
        return {
            "id": str(row[0]),
            "username": row[1],
            "email": row[2],
            "password_hash": row[3],
            "security_question": row[4],
            "security_answer_hash": row[5],
            "password_reset_locked_until": row[6],
            "role": row[7],
            "status": row[8],
        }