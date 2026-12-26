"""Durable PostgreSQL and in-memory persistence for background ingestion jobs."""

import asyncio
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Literal, Optional, Protocol
from uuid import uuid4

from psycopg_pool import AsyncConnectionPool

from app.models.schemas import DocumentVisibility, IngestionJobStatus


VALID_JOB_STATUSES = frozenset(
    {"queued", "running", "completed", "failed", "cancelled"}
)
RETRYABLE_JOB_STATUSES = frozenset({"failed", "cancelled"})


@dataclass(frozen=True)
class IngestionJobRecord:
    """Immutable snapshot of a single document ingestion job."""

    id: str
    owner_user_id: str
    source_type: Literal["text", "url", "pdf"]
    source_name: str | None
    visibility: DocumentVisibility
    status: IngestionJobStatus
    stage: str
    progress_current: int
    progress_total: int
    progress_percent: int
    chunks_created: int | None
    error_message: str | None
    cancel_requested: bool
    payload_path: str | None
    task: str | None
    instruction: str | None
    created_at: datetime
    started_at: datetime | None
    updated_at: datetime
    finished_at: datetime | None


class IngestionJobRepository(Protocol):
    """Persistence contract for durable background ingestion jobs."""

    async def setup(self) -> None: ...

    async def recover_interrupted_jobs(self) -> int: ...

    async def create(
        self,
        *,
        job_id: str,
        owner_user_id: str,
        source_type: Literal["text", "url", "pdf"],
        source_name: str | None,
        visibility: DocumentVisibility,
        payload_path: str,
        task: str | None = None,
        instruction: str | None = None,
    ) -> IngestionJobRecord: ...

    async def get(
        self,
        job_id: str,
        *,
        owner_user_id: str | None = None,
    ) -> Optional[IngestionJobRecord]: ...

    async def list_for_owner(
        self,
        owner_user_id: str,
        *,
        status: str | None = None,
        limit: int = 50,
    ) -> list[IngestionJobRecord]: ...

    async def claim_next_queued(self) -> Optional[IngestionJobRecord]: ...

    async def update_progress(
        self,
        job_id: str,
        *,
        stage: str,
        progress_current: int,
        progress_total: int,
        progress_percent: int,
    ) -> None: ...

    async def mark_completed(
        self,
        job_id: str,
        *,
        chunks_created: int,
    ) -> None: ...

    async def mark_failed(
        self,
        job_id: str,
        *,
        stage: str,
        error_message: str,
        clear_payload: bool = False,
    ) -> None: ...

    async def mark_cancelled(self, job_id: str) -> None: ...

    async def request_cancel(
        self,
        job_id: str,
        *,
        owner_user_id: str,
    ) -> tuple[Optional[IngestionJobRecord], bool]: ...

    async def is_cancel_requested(self, job_id: str) -> bool: ...

    async def requeue_for_retry(
        self,
        job_id: str,
        *,
        owner_user_id: str,
    ) -> Optional[IngestionJobRecord]: ...


class PostgresIngestionJobRepository:
    """Persist ingestion job state in PostgreSQL using atomic row locking."""

    _SELECT_COLUMNS = (
        "id, owner_user_id, source_type, source_name, visibility, status, "
        "stage, progress_current, progress_total, progress_percent, "
        "chunks_created, error_message, cancel_requested, payload_path, "
        "task, instruction, created_at, started_at, updated_at, finished_at"
    )

    def __init__(self, pool: AsyncConnectionPool) -> None:
        self.pool = pool

    async def setup(self) -> None:
        """Create the ingestion_jobs table and indexes if absent."""
        async with self.pool.connection() as conn:
            await conn.execute(
                """
                CREATE TABLE IF NOT EXISTS ingestion_jobs (
                    id TEXT PRIMARY KEY,
                    owner_user_id TEXT NOT NULL,
                    source_type TEXT NOT NULL
                        CHECK (source_type IN ('text', 'url', 'pdf')),
                    source_name TEXT,
                    visibility TEXT NOT NULL
                        CHECK (visibility IN ('shared', 'private')),
                    status TEXT NOT NULL
                        CHECK (status IN (
                            'queued', 'running', 'completed', 'failed', 'cancelled'
                        )),
                    stage TEXT NOT NULL DEFAULT 'queued',
                    progress_current INT NOT NULL DEFAULT 0,
                    progress_total INT NOT NULL DEFAULT 0,
                    progress_percent INT NOT NULL DEFAULT 0
                        CHECK (progress_percent BETWEEN 0 AND 100),
                    chunks_created INT,
                    error_message TEXT,
                    cancel_requested BOOLEAN NOT NULL DEFAULT FALSE,
                    payload_path TEXT,
                    task TEXT,
                    instruction TEXT,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    started_at TIMESTAMPTZ,
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    finished_at TIMESTAMPTZ
                )
                """
            )
            await conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_ingestion_jobs_owner_created
                ON ingestion_jobs (owner_user_id, created_at DESC)
                """
            )
            await conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_ingestion_jobs_status_created
                ON ingestion_jobs (status, created_at ASC)
                """
            )

    @staticmethod
    def _ensure_utc(value: datetime | None) -> datetime | None:
        if value is None:
            return None
        return value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)

    @classmethod
    def _row_to_record(cls, row: tuple) -> IngestionJobRecord:
        return IngestionJobRecord(
            id=str(row[0]),
            owner_user_id=str(row[1]),
            source_type=row[2],
            source_name=row[3],
            visibility=row[4],
            status=row[5],
            stage=row[6],
            progress_current=int(row[7]),
            progress_total=int(row[8]),
            progress_percent=int(row[9]),
            chunks_created=int(row[10]) if row[10] is not None else None,
            error_message=row[11],
            cancel_requested=bool(row[12]),
            payload_path=row[13],
            task=row[14],
            instruction=row[15],
            created_at=cls._ensure_utc(row[16]),
            started_at=cls._ensure_utc(row[17]),
            updated_at=cls._ensure_utc(row[18]),
            finished_at=cls._ensure_utc(row[19]),
        )

    async def recover_interrupted_jobs(self) -> int:
        """Mark any jobs left in 'running' state after a restart as retryable failures."""
        now = datetime.now(timezone.utc)
        async with self.pool.connection() as conn:
            cur = await conn.execute(
                """
                UPDATE ingestion_jobs
                SET status = 'failed',
                    stage = 'failed',
                    error_message = 'Interrupted by server restart. You can retry this job.',
                    updated_at = %s,
                    finished_at = %s
                WHERE status = 'running'
                """,
                (now, now),
            )
            return cur.rowcount

    async def create(
        self,
        *,
        job_id: str,
        owner_user_id: str,
        source_type: Literal["text", "url", "pdf"],
        source_name: str | None,
        visibility: DocumentVisibility,
        payload_path: str,
        task: str | None = None,
        instruction: str | None = None,
    ) -> IngestionJobRecord:
        """Insert a new queued ingestion job."""
        now = datetime.now(timezone.utc)
        async with self.pool.connection() as conn:
            await conn.execute(
                """
                INSERT INTO ingestion_jobs (
                    id, owner_user_id, source_type, source_name, visibility,
                    status, stage, progress_current, progress_total, progress_percent,
                    cancel_requested, payload_path, task, instruction,
                    created_at, updated_at
                )
                VALUES (
                    %s, %s, %s, %s, %s,
                    'queued', 'queued', 0, 0, 0,
                    FALSE, %s, %s, %s,
                    %s, %s
                )
                """,
                (
                    job_id,
                    owner_user_id,
                    source_type,
                    source_name,
                    visibility,
                    payload_path,
                    task,
                    instruction,
                    now,
                    now,
                ),
            )
        record = await self.get(job_id)
        if record is None:
            raise RuntimeError("Ingestion job vanished immediately after creation.")
        return record

    async def get(
        self,
        job_id: str,
        *,
        owner_user_id: str | None = None,
    ) -> Optional[IngestionJobRecord]:
        """Fetch one job by ID, optionally enforcing ownership."""
        async with self.pool.connection() as conn:
            if owner_user_id is None:
                cur = await conn.execute(
                    f"SELECT {self._SELECT_COLUMNS} FROM ingestion_jobs WHERE id = %s",
                    (job_id,),
                )
            else:
                cur = await conn.execute(
                    f"SELECT {self._SELECT_COLUMNS} FROM ingestion_jobs "
                    "WHERE id = %s AND owner_user_id = %s",
                    (job_id, owner_user_id),
                )
            row = await cur.fetchone()
            return self._row_to_record(row) if row else None

    async def list_for_owner(
        self,
        owner_user_id: str,
        *,
        status: str | None = None,
        limit: int = 50,
    ) -> list[IngestionJobRecord]:
        """List recent jobs belonging to one administrator, newest first."""
        if status is not None and status not in VALID_JOB_STATUSES:
            raise ValueError(f"Invalid job status filter: {status}")

        bounded_limit = max(1, min(limit, 200))
        async with self.pool.connection() as conn:
            if status is None:
                cur = await conn.execute(
                    f"SELECT {self._SELECT_COLUMNS} FROM ingestion_jobs "
                    "WHERE owner_user_id = %s ORDER BY created_at DESC LIMIT %s",
                    (owner_user_id, bounded_limit),
                )
            else:
                cur = await conn.execute(
                    f"SELECT {self._SELECT_COLUMNS} FROM ingestion_jobs "
                    "WHERE owner_user_id = %s AND status = %s "
                    "ORDER BY created_at DESC LIMIT %s",
                    (owner_user_id, status, bounded_limit),
                )
            rows = await cur.fetchall()
            return [self._row_to_record(row) for row in rows]

    async def claim_next_queued(self) -> Optional[IngestionJobRecord]:
        """Atomically claim the oldest queued job using FOR UPDATE SKIP LOCKED."""
        now = datetime.now(timezone.utc)
        async with self.pool.connection() as conn:
            async with conn.transaction():
                cur = await conn.execute(
                    """
                    SELECT id FROM ingestion_jobs
                    WHERE status = 'queued' AND cancel_requested = FALSE
                    ORDER BY created_at ASC
                    FOR UPDATE SKIP LOCKED
                    LIMIT 1
                    """
                )
                row = await cur.fetchone()
                if row is None:
                    return None

                job_id = str(row[0])
                cur = await conn.execute(
                    f"""
                    UPDATE ingestion_jobs
                    SET status = 'running',
                        stage = 'starting',
                        started_at = %s,
                        updated_at = %s
                    WHERE id = %s
                    RETURNING {self._SELECT_COLUMNS}
                    """,
                    (now, now, job_id),
                )
                claimed_row = await cur.fetchone()
                return self._row_to_record(claimed_row) if claimed_row else None

    async def update_progress(
        self,
        job_id: str,
        *,
        stage: str,
        progress_current: int,
        progress_total: int,
        progress_percent: int,
    ) -> None:
        """Persist current stage and progress percentage for a running job."""
        now = datetime.now(timezone.utc)
        bounded_pct = max(0, min(100, progress_percent))
        async with self.pool.connection() as conn:
            await conn.execute(
                """
                UPDATE ingestion_jobs
                SET stage = %s,
                    progress_current = %s,
                    progress_total = %s,
                    progress_percent = %s,
                    updated_at = %s
                WHERE id = %s AND status = 'running'
                """,
                (stage, progress_current, progress_total, bounded_pct, now, job_id),
            )

    async def mark_completed(
        self,
        job_id: str,
        *,
        chunks_created: int,
    ) -> None:
        """Mark a job completed and clear its staging payload path."""
        now = datetime.now(timezone.utc)
        async with self.pool.connection() as conn:
            await conn.execute(
                """
                UPDATE ingestion_jobs
                SET status = 'completed',
                    stage = 'completed',
                    progress_percent = 100,
                    chunks_created = %s,
                    error_message = NULL,
                    payload_path = NULL,
                    updated_at = %s,
                    finished_at = %s
                WHERE id = %s
                """,
                (chunks_created, now, now, job_id),
            )

    async def mark_failed(
        self,
        job_id: str,
        *,
        stage: str,
        error_message: str,
        clear_payload: bool = False,
    ) -> None:
        """Mark a job failed, optionally clearing payload_path to prevent retry."""
        now = datetime.now(timezone.utc)
        async with self.pool.connection() as conn:
            if clear_payload:
                await conn.execute(
                    """
                    UPDATE ingestion_jobs
                    SET status = 'failed',
                        stage = %s,
                        error_message = %s,
                        payload_path = NULL,
                        updated_at = %s,
                        finished_at = %s
                    WHERE id = %s
                    """,
                    (stage, error_message, now, now, job_id),
                )
            else:
                await conn.execute(
                    """
                    UPDATE ingestion_jobs
                    SET status = 'failed',
                        stage = %s,
                        error_message = %s,
                        updated_at = %s,
                        finished_at = %s
                    WHERE id = %s
                    """,
                    (stage, error_message, now, now, job_id),
                )

    async def mark_cancelled(self, job_id: str) -> None:
        """Finalize cancellation of a running job and clear its staging path."""
        now = datetime.now(timezone.utc)
        async with self.pool.connection() as conn:
            await conn.execute(
                """
                UPDATE ingestion_jobs
                SET status = 'cancelled',
                    stage = 'cancelled',
                    cancel_requested = TRUE,
                    error_message = 'Cancelled by administrator.',
                    payload_path = NULL,
                    updated_at = %s,
                    finished_at = %s
                WHERE id = %s
                """,
                (now, now, job_id),
            )

    async def request_cancel(
        self,
        job_id: str,
        *,
        owner_user_id: str,
    ) -> tuple[Optional[IngestionJobRecord], bool]:
        """Cancel a queued job immediately or flag a running job for cancellation.

        Returns `(record, was_running)`. Raises ValueError if already terminal.
        """
        now = datetime.now(timezone.utc)
        async with self.pool.connection() as conn:
            async with conn.transaction():
                cur = await conn.execute(
                    f"SELECT {self._SELECT_COLUMNS} FROM ingestion_jobs "
                    "WHERE id = %s AND owner_user_id = %s FOR UPDATE",
                    (job_id, owner_user_id),
                )
                row = await cur.fetchone()
                if row is None:
                    return None, False

                record = self._row_to_record(row)
                if record.status in ("completed", "failed", "cancelled"):
                    raise ValueError(
                        f"Cannot cancel job in '{record.status}' state."
                    )

                if record.status == "queued":
                    cur = await conn.execute(
                        f"""
                        UPDATE ingestion_jobs
                        SET status = 'cancelled',
                            stage = 'cancelled',
                            cancel_requested = TRUE,
                            error_message = 'Cancelled by administrator.',
                            payload_path = NULL,
                            updated_at = %s,
                            finished_at = %s
                        WHERE id = %s
                        RETURNING {self._SELECT_COLUMNS}
                        """,
                        (now, now, job_id),
                    )
                    updated = await cur.fetchone()
                    return self._row_to_record(updated), False

                # Job is running: set cancel_requested so worker stops it.
                cur = await conn.execute(
                    f"""
                    UPDATE ingestion_jobs
                    SET cancel_requested = TRUE,
                        updated_at = %s
                    WHERE id = %s
                    RETURNING {self._SELECT_COLUMNS}
                    """,
                    (now, job_id),
                )
                updated = await cur.fetchone()
                return self._row_to_record(updated), True

    async def is_cancel_requested(self, job_id: str) -> bool:
        """Check whether an administrator has requested cancellation for job_id."""
        async with self.pool.connection() as conn:
            cur = await conn.execute(
                "SELECT cancel_requested FROM ingestion_jobs WHERE id = %s",
                (job_id,),
            )
            row = await cur.fetchone()
            return bool(row[0]) if row else False

    async def requeue_for_retry(
        self,
        job_id: str,
        *,
        owner_user_id: str,
    ) -> Optional[IngestionJobRecord]:
        """Re-queue a failed or cancelled job whose staging artifact still exists."""
        now = datetime.now(timezone.utc)
        async with self.pool.connection() as conn:
            async with conn.transaction():
                cur = await conn.execute(
                    f"SELECT {self._SELECT_COLUMNS} FROM ingestion_jobs "
                    "WHERE id = %s AND owner_user_id = %s FOR UPDATE",
                    (job_id, owner_user_id),
                )
                row = await cur.fetchone()
                if row is None:
                    return None

                record = self._row_to_record(row)
                if record.status not in RETRYABLE_JOB_STATUSES:
                    raise ValueError(
                        f"Only failed or cancelled jobs can be retried "
                        f"(current status: '{record.status}')."
                    )
                if not record.payload_path:
                    raise ValueError(
                        "This job can no longer be retried because its staging "
                        "file was removed (re-upload if needed)."
                    )

                cur = await conn.execute(
                    f"""
                    UPDATE ingestion_jobs
                    SET status = 'queued',
                        stage = 'queued',
                        progress_current = 0,
                        progress_total = 0,
                        progress_percent = 0,
                        chunks_created = NULL,
                        error_message = NULL,
                        cancel_requested = FALSE,
                        started_at = NULL,
                        finished_at = NULL,
                        updated_at = %s
                    WHERE id = %s
                    RETURNING {self._SELECT_COLUMNS}
                    """,
                    (now, job_id),
                )
                updated = await cur.fetchone()
                return self._row_to_record(updated) if updated else None


class InMemoryIngestionJobRepository:
    """In-memory job repository for unit tests and APP_ENV=test."""

    def __init__(self) -> None:
        self._jobs: dict[str, IngestionJobRecord] = {}
        self._lock = asyncio.Lock()

    async def setup(self) -> None:
        return None

    async def recover_interrupted_jobs(self) -> int:
        now = datetime.now(timezone.utc)
        recovered = 0
        async with self._lock:
            for job_id, job in list(self._jobs.items()):
                if job.status == "running":
                    self._jobs[job_id] = replace(
                        job,
                        status="failed",
                        stage="failed",
                        error_message=(
                            "Interrupted by server restart. You can retry this job."
                        ),
                        updated_at=now,
                        finished_at=now,
                    )
                    recovered += 1
        return recovered

    async def create(
        self,
        *,
        job_id: str,
        owner_user_id: str,
        source_type: Literal["text", "url", "pdf"],
        source_name: str | None,
        visibility: DocumentVisibility,
        payload_path: str,
        task: str | None = None,
        instruction: str | None = None,
    ) -> IngestionJobRecord:
        now = datetime.now(timezone.utc)
        record = IngestionJobRecord(
            id=job_id or str(uuid4()),
            owner_user_id=owner_user_id,
            source_type=source_type,
            source_name=source_name,
            visibility=visibility,
            status="queued",
            stage="queued",
            progress_current=0,
            progress_total=0,
            progress_percent=0,
            chunks_created=None,
            error_message=None,
            cancel_requested=False,
            payload_path=payload_path,
            task=task,
            instruction=instruction,
            created_at=now,
            started_at=None,
            updated_at=now,
            finished_at=None,
        )
        async with self._lock:
            self._jobs[record.id] = record
        return record

    async def get(
        self,
        job_id: str,
        *,
        owner_user_id: str | None = None,
    ) -> Optional[IngestionJobRecord]:
        async with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            if owner_user_id is not None and job.owner_user_id != owner_user_id:
                return None
            return job

    async def list_for_owner(
        self,
        owner_user_id: str,
        *,
        status: str | None = None,
        limit: int = 50,
    ) -> list[IngestionJobRecord]:
        if status is not None and status not in VALID_JOB_STATUSES:
            raise ValueError(f"Invalid job status filter: {status}")

        async with self._lock:
            matched = [
                job
                for job in self._jobs.values()
                if job.owner_user_id == owner_user_id
                and (status is None or job.status == status)
            ]
        matched.sort(key=lambda item: item.created_at, reverse=True)
        return matched[: max(1, min(limit, 200))]

    async def claim_next_queued(self) -> Optional[IngestionJobRecord]:
        now = datetime.now(timezone.utc)
        async with self._lock:
            queued = [
                job
                for job in self._jobs.values()
                if job.status == "queued" and not job.cancel_requested
            ]
            if not queued:
                return None
            queued.sort(key=lambda item: item.created_at)
            target = queued[0]
            updated = replace(
                target,
                status="running",
                stage="starting",
                started_at=now,
                updated_at=now,
            )
            self._jobs[target.id] = updated
            return updated

    async def update_progress(
        self,
        job_id: str,
        *,
        stage: str,
        progress_current: int,
        progress_total: int,
        progress_percent: int,
    ) -> None:
        now = datetime.now(timezone.utc)
        bounded_pct = max(0, min(100, progress_percent))
        async with self._lock:
            job = self._jobs.get(job_id)
            if job is not None and job.status == "running":
                self._jobs[job_id] = replace(
                    job,
                    stage=stage,
                    progress_current=progress_current,
                    progress_total=progress_total,
                    progress_percent=bounded_pct,
                    updated_at=now,
                )

    async def mark_completed(
        self,
        job_id: str,
        *,
        chunks_created: int,
    ) -> None:
        now = datetime.now(timezone.utc)
        async with self._lock:
            job = self._jobs.get(job_id)
            if job is not None:
                self._jobs[job_id] = replace(
                    job,
                    status="completed",
                    stage="completed",
                    progress_percent=100,
                    chunks_created=chunks_created,
                    error_message=None,
                    payload_path=None,
                    updated_at=now,
                    finished_at=now,
                )

    async def mark_failed(
        self,
        job_id: str,
        *,
        stage: str,
        error_message: str,
        clear_payload: bool = False,
    ) -> None:
        now = datetime.now(timezone.utc)
        async with self._lock:
            job = self._jobs.get(job_id)
            if job is not None:
                self._jobs[job_id] = replace(
                    job,
                    status="failed",
                    stage=stage,
                    error_message=error_message,
                    payload_path=None if clear_payload else job.payload_path,
                    updated_at=now,
                    finished_at=now,
                )

    async def mark_cancelled(self, job_id: str) -> None:
        now = datetime.now(timezone.utc)
        async with self._lock:
            job = self._jobs.get(job_id)
            if job is not None:
                self._jobs[job_id] = replace(
                    job,
                    status="cancelled",
                    stage="cancelled",
                    cancel_requested=True,
                    error_message="Cancelled by administrator.",
                    payload_path=None,
                    updated_at=now,
                    finished_at=now,
                )

    async def request_cancel(
        self,
        job_id: str,
        *,
        owner_user_id: str,
    ) -> tuple[Optional[IngestionJobRecord], bool]:
        now = datetime.now(timezone.utc)
        async with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.owner_user_id != owner_user_id:
                return None, False

            if job.status in ("completed", "failed", "cancelled"):
                raise ValueError(
                    f"Cannot cancel job in '{job.status}' state."
                )

            if job.status == "queued":
                updated = replace(
                    job,
                    status="cancelled",
                    stage="cancelled",
                    cancel_requested=True,
                    error_message="Cancelled by administrator.",
                    payload_path=None,
                    updated_at=now,
                    finished_at=now,
                )
                self._jobs[job_id] = updated
                return updated, False

            updated = replace(
                job,
                cancel_requested=True,
                updated_at=now,
            )
            self._jobs[job_id] = updated
            return updated, True

    async def is_cancel_requested(self, job_id: str) -> bool:
        async with self._lock:
            job = self._jobs.get(job_id)
            return bool(job.cancel_requested) if job is not None else False

    async def requeue_for_retry(
        self,
        job_id: str,
        *,
        owner_user_id: str,
    ) -> Optional[IngestionJobRecord]:
        now = datetime.now(timezone.utc)
        async with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.owner_user_id != owner_user_id:
                return None

            if job.status not in RETRYABLE_JOB_STATUSES:
                raise ValueError(
                    f"Only failed or cancelled jobs can be retried "
                    f"(current status: '{job.status}')."
                )
            if not job.payload_path:
                raise ValueError(
                    "This job can no longer be retried because its staging "
                    "file was removed (re-upload if needed)."
                )

            updated = replace(
                job,
                status="queued",
                stage="queued",
                progress_current=0,
                progress_total=0,
                progress_percent=0,
                chunks_created=None,
                error_message=None,
                cancel_requested=False,
                started_at=None,
                finished_at=None,
                updated_at=now,
            )
            self._jobs[job_id] = updated
            return updated
