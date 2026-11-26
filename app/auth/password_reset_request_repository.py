"""Persistence for password reset requests.

A request has one of the following statuses:

- pending_question: created, waiting for the user to answer the
  security question.
- pending_approval: user answered correctly, waiting for an admin
  to approve or reject.
- approved: admin approved, waiting for the user to set a new password.
- consumed: password has been reset; the request is done.
- rejected: admin rejected the request.
- expired: request TTL elapsed, or three wrong answers were given.

Only one request per user should be active at a time. `expire_active`
enforces that invariant before a new request is created.
"""

import asyncio
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional, Protocol

from psycopg_pool import AsyncConnectionPool


PASSWORD_RESET_STATUSES = {
    "pending_question",
    "pending_approval",
    "approved",
    "consumed",
    "rejected",
    "expired",
}


@dataclass(frozen=True)
class PasswordResetRequestRecord:
    id: str
    user_id: str
    status: str
    attempts: int
    created_at: datetime
    expires_at: datetime
    approved_at: Optional[datetime]
    consumed_at: Optional[datetime]


@dataclass(frozen=True)
class PasswordResetRequestWithUser:
    request: PasswordResetRequestRecord
    username: str
    email: str


class PasswordResetRequestRepository(Protocol):
    async def setup(self) -> None: ...
    async def expire_active_for_user(self, user_id: str) -> None: ...
    async def create(
        self, user_id: str, ttl_minutes: int
    ) -> PasswordResetRequestRecord: ...
    async def get(
        self, request_id: str
    ) -> Optional[PasswordResetRequestRecord]: ...
    async def increment_attempts(self, request_id: str) -> int: ...
    async def update_status(self, request_id: str, status: str) -> bool: ...
    async def list_with_user(
        self, status: str
    ) -> list[PasswordResetRequestWithUser]: ...


class PostgresPasswordResetRequestRepository:
    def __init__(self, pool: AsyncConnectionPool) -> None:
        self.pool = pool

    async def setup(self) -> None:
        async with self.pool.connection() as conn:
            await conn.execute(
                """
                CREATE TABLE IF NOT EXISTS password_reset_requests (
                    id UUID PRIMARY KEY,
                    user_id UUID NOT NULL
                        REFERENCES users(id) ON DELETE CASCADE,
                    status TEXT NOT NULL CHECK (status IN (
                        'pending_question','pending_approval',
                        'approved','consumed','rejected','expired'
                    )),
                    attempts INT NOT NULL DEFAULT 0,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    expires_at TIMESTAMPTZ NOT NULL,
                    approved_at TIMESTAMPTZ,
                    consumed_at TIMESTAMPTZ
                )
                """
            )
            await conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_pwd_reset_user "
                "ON password_reset_requests (user_id)"
            )
            await conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_pwd_reset_status "
                "ON password_reset_requests (status)"
            )

    async def expire_active_for_user(self, user_id: str) -> None:
        async with self.pool.connection() as conn:
            await conn.execute(
                """
                UPDATE password_reset_requests
                SET status = 'expired'
                WHERE user_id = %s
                  AND status IN ('pending_question', 'pending_approval')
                """,
                (user_id,),
            )

    async def create(
        self, user_id: str, ttl_minutes: int
    ) -> PasswordResetRequestRecord:
        from datetime import timedelta

        now = datetime.now(timezone.utc)
        request_id = str(uuid.uuid4())
        expires_at = now + timedelta(minutes=ttl_minutes)

        async with self.pool.connection() as conn:
            await conn.execute(
                """
                INSERT INTO password_reset_requests
                    (id, user_id, status, attempts, created_at, expires_at)
                VALUES (%s, %s, 'pending_question', 0, %s, %s)
                """,
                (request_id, user_id, now, expires_at),
            )
        return PasswordResetRequestRecord(
            id=request_id,
            user_id=user_id,
            status="pending_question",
            attempts=0,
            created_at=now,
            expires_at=expires_at,
            approved_at=None,
            consumed_at=None,
        )

    async def get(
        self, request_id: str
    ) -> Optional[PasswordResetRequestRecord]:
        async with self.pool.connection() as conn:
            cur = await conn.execute(
                """
                SELECT id, user_id, status, attempts, created_at,
                       expires_at, approved_at, consumed_at
                FROM password_reset_requests WHERE id = %s
                """,
                (request_id,),
            )
            row = await cur.fetchone()
            return self._row_to_record(row) if row else None

    async def increment_attempts(self, request_id: str) -> int:
        async with self.pool.connection() as conn:
            cur = await conn.execute(
                """
                UPDATE password_reset_requests
                SET attempts = attempts + 1
                WHERE id = %s
                RETURNING attempts
                """,
                (request_id,),
            )
            row = await cur.fetchone()
            return int(row[0]) if row else 0

    async def update_status(self, request_id: str, status: str) -> bool:
        if status not in PASSWORD_RESET_STATUSES:
            raise ValueError(f"Invalid status: {status}")

        now = datetime.now(timezone.utc)
        async with self.pool.connection() as conn:
            if status == "approved":
                cur = await conn.execute(
                    "UPDATE password_reset_requests SET status = %s, "
                    "approved_at = %s WHERE id = %s",
                    (status, now, request_id),
                )
            elif status == "consumed":
                cur = await conn.execute(
                    "UPDATE password_reset_requests SET status = %s, "
                    "consumed_at = %s WHERE id = %s",
                    (status, now, request_id),
                )
            else:
                cur = await conn.execute(
                    "UPDATE password_reset_requests SET status = %s "
                    "WHERE id = %s",
                    (status, request_id),
                )
            return cur.rowcount > 0

    async def extend_expiry(
        self, request_id: str, new_expires_at: datetime
    ) -> bool:
        """Extend the expiry timestamp of a request.

        Called when an admin approves: gives the user a fresh window to
        set a new password without re-issuing a new request.
        """
        async with self.pool.connection() as conn:
            cur = await conn.execute(
                "UPDATE password_reset_requests SET expires_at = %s "
                "WHERE id = %s",
                (new_expires_at, request_id),
            )
            return cur.rowcount > 0

    async def list_with_user(
        self, status: str
    ) -> list[PasswordResetRequestWithUser]:
        if status not in PASSWORD_RESET_STATUSES:
            raise ValueError(f"Invalid status filter: {status}")

        async with self.pool.connection() as conn:
            cur = await conn.execute(
                """
                SELECT r.id, r.user_id, r.status, r.attempts,
                       r.created_at, r.expires_at, r.approved_at,
                       r.consumed_at, u.username, u.email
                FROM password_reset_requests r
                JOIN users u ON u.id = r.user_id
                WHERE r.status = %s
                ORDER BY r.created_at
                """,
                (status,),
            )
            rows = await cur.fetchall()
            return [
                PasswordResetRequestWithUser(
                    request=self._row_to_record(row[:8]),
                    username=row[8],
                    email=row[9],
                )
                for row in rows
            ]

    @staticmethod
    def _row_to_record(row: tuple) -> PasswordResetRequestRecord:
        return PasswordResetRequestRecord(
            id=str(row[0]),
            user_id=str(row[1]),
            status=row[2],
            attempts=int(row[3]),
            created_at=row[4],
            expires_at=row[5],
            approved_at=row[6],
            consumed_at=row[7],
        )


class InMemoryPasswordResetRequestRepository:
    def __init__(self) -> None:
        self._rows: dict[str, PasswordResetRequestRecord] = {}
        # Parallel store of username/email for the admin listing.
        self._user_info: dict[str, tuple[str, str]] = {}
        self._lock = asyncio.Lock()

    async def setup(self) -> None:
        return None

    async def expire_active_for_user(self, user_id: str) -> None:
        async with self._lock:
            for rid, row in list(self._rows.items()):
                if (
                    row.user_id == user_id
                    and row.status in ("pending_question", "pending_approval")
                ):
                    self._rows[rid] = PasswordResetRequestRecord(
                        **{**row.__dict__, "status": "expired"}
                    )

    async def create(
        self, user_id: str, ttl_minutes: int
    ) -> PasswordResetRequestRecord:
        from datetime import timedelta

        now = datetime.now(timezone.utc)
        record = PasswordResetRequestRecord(
            id=str(uuid.uuid4()),
            user_id=user_id,
            status="pending_question",
            attempts=0,
            created_at=now,
            expires_at=now + timedelta(minutes=ttl_minutes),
            approved_at=None,
            consumed_at=None,
        )
        async with self._lock:
            self._rows[record.id] = record
        return record

    def register_user_info(
        self, user_id: str, username: str, email: str
    ) -> None:
        """In-memory only: cache user info for admin listing lookups."""
        self._user_info[user_id] = (username, email)

    async def get(
        self, request_id: str
    ) -> Optional[PasswordResetRequestRecord]:
        return self._rows.get(request_id)

    async def increment_attempts(self, request_id: str) -> int:
        async with self._lock:
            row = self._rows.get(request_id)
            if row is None:
                return 0
            updated = PasswordResetRequestRecord(
                **{**row.__dict__, "attempts": row.attempts + 1}
            )
            self._rows[request_id] = updated
            return updated.attempts

    async def update_status(self, request_id: str, status: str) -> bool:
        if status not in PASSWORD_RESET_STATUSES:
            raise ValueError(f"Invalid status: {status}")

        now = datetime.now(timezone.utc)
        async with self._lock:
            row = self._rows.get(request_id)
            if row is None:
                return False
            patch = {"status": status}
            if status == "approved":
                patch["approved_at"] = now
            elif status == "consumed":
                patch["consumed_at"] = now
            self._rows[request_id] = PasswordResetRequestRecord(
                **{**row.__dict__, **patch}
            )
            return True

    async def extend_expiry(
        self, request_id: str, new_expires_at: datetime
    ) -> bool:
        async with self._lock:
            row = self._rows.get(request_id)
            if row is None:
                return False
            self._rows[request_id] = PasswordResetRequestRecord(
                **{**row.__dict__, "expires_at": new_expires_at}
            )
            return True

    async def list_with_user(
        self, status: str
    ) -> list[PasswordResetRequestWithUser]:
        if status not in PASSWORD_RESET_STATUSES:
            raise ValueError(f"Invalid status filter: {status}")
        result = []
        for row in self._rows.values():
            if row.status != status:
                continue
            username, email = self._user_info.get(
                row.user_id, ("unknown", "unknown@local")
            )
            result.append(
                PasswordResetRequestWithUser(
                    request=row, username=username, email=email
                )
            )
        return result