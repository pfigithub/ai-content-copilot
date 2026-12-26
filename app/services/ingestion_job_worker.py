"""Lightweight PostgreSQL-backed async worker for durable document ingestion."""

import asyncio
import json
import logging
import os
from pathlib import Path
import tempfile
import time

from app.config import settings
from app.exceptions import AppError
from app.models.schemas import (
    ContentRequest,
    DocumentVisibility,
    IngestionJobResponse,
    NormalizedContent,
)
from app.providers.model_router import PrivacyScope, model_privacy_scope
from app.services.document_ingestion_service import DocumentIngestionService
from app.services.guardrail_service import (
    IngestionGuardrail,
    SecurityViolationError,
)
from app.services.ingestion_job_repository import (
    RETRYABLE_JOB_STATUSES,
    IngestionJobRecord,
    IngestionJobRepository,
)
from app.services.ingestion_metrics import (
    IngestionMetrics,
    ingestion_metrics_scope,
    ingestion_progress_scope,
    log_ingestion_metrics,
)
from app.services.input_service import normalize_content
from app.services.language_service import detect_language
from app.services.pdf_service import extract_text_from_pdf


logger = logging.getLogger(__name__)


def resolve_staging_dir(override: Path | None = None) -> Path:
    """Return the staging directory kept strictly outside the MCP workspace."""
    if override is not None:
        target = override
    elif settings.ingestion_staging_dir.strip():
        target = Path(settings.ingestion_staging_dir.strip())
    else:
        target = Path(tempfile.gettempdir()) / "ai_content_copilot_jobs"

    target.mkdir(parents=True, exist_ok=True)
    return target


def safe_remove_file(file_path: str | None) -> None:
    """Best-effort removal of a staged ingestion artifact without raising."""
    if not file_path:
        return
    try:
        path = Path(file_path)
        if path.is_file():
            path.unlink()
    except OSError as exc:
        logger.warning(
            "Could not delete staged ingestion file (%s).",
            type(exc).__name__,
        )


def job_record_to_response(record: IngestionJobRecord) -> IngestionJobResponse:
    """Convert an internal job record into the safe public API schema."""
    can_retry = (
        record.status in RETRYABLE_JOB_STATUSES
        and bool(record.payload_path)
        and Path(record.payload_path).is_file()
    )
    return IngestionJobResponse(
        job_id=record.id,
        source_type=record.source_type,
        source=record.source_name,
        visibility=record.visibility,
        status=record.status,
        stage=record.stage,
        progress_current=record.progress_current,
        progress_total=record.progress_total,
        progress_percent=record.progress_percent,
        chunks_created=record.chunks_created,
        error_message=record.error_message,
        cancel_requested=record.cancel_requested,
        can_retry=can_retry,
        created_at=record.created_at,
        started_at=record.started_at,
        updated_at=record.updated_at,
        finished_at=record.finished_at,
    )


class IngestionJobWorker:
    """Process durable ingestion jobs sequentially with real task cancellation."""

    def __init__(
        self,
        *,
        repository: IngestionJobRepository,
        ingestion_service: DocumentIngestionService,
        poll_interval_seconds: float = 1.0,
        staging_dir: Path | None = None,
    ) -> None:
        self.repository = repository
        self.ingestion_service = ingestion_service
        self.poll_interval_seconds = max(0.05, poll_interval_seconds)
        self.staging_dir = resolve_staging_dir(staging_dir)

        self._loop_task: asyncio.Task | None = None
        self._running_tasks: dict[str, asyncio.Task] = {}
        self._wake_event: asyncio.Event | None = None
        self._stopping = False

    async def start(self) -> None:
        """Recover interrupted jobs from any prior crash and start the worker loop."""
        self._stopping = False
        self._wake_event = asyncio.Event()
        recovered = await self.repository.recover_interrupted_jobs()
        if recovered:
            logger.warning(
                "Recovered %d interrupted ingestion job(s) from prior run.",
                recovered,
            )
        self._loop_task = asyncio.create_task(
            self._run_loop(),
            name="ingestion-job-worker",
        )
        logger.info("IngestionJobWorker started.")

    async def stop(self) -> None:
        """Stop the worker loop and cleanly cancel any in-flight job task."""
        self._stopping = True
        if self._wake_event is not None:
            self._wake_event.set()

        for task in list(self._running_tasks.values()):
            task.cancel()

        if self._running_tasks:
            await asyncio.gather(
                *list(self._running_tasks.values()),
                return_exceptions=True,
            )

        if self._loop_task is not None:
            self._loop_task.cancel()
            await asyncio.gather(self._loop_task, return_exceptions=True)
            self._loop_task = None

        logger.info("IngestionJobWorker stopped.")

    def notify_new_job(self) -> None:
        """Wake the background worker immediately when a job is queued or retried."""
        if self._wake_event is not None:
            self._wake_event.set()

    def build_staging_path(self, job_id: str, extension: str) -> Path:
        """Create a UUID-only staging path (never incorporates user filenames)."""
        clean_ext = extension if extension.startswith(".") else f".{extension}"
        self.staging_dir.mkdir(parents=True, exist_ok=True)
        return self.staging_dir / f"{job_id}{clean_ext}"

    async def cancel_job(
        self,
        job_id: str,
        *,
        owner_user_id: str,
    ) -> IngestionJobRecord | None:
        """Cancel a queued job immediately or interrupt a running job task."""
        existing = await self.repository.get(job_id, owner_user_id=owner_user_id)
        if existing is None:
            return None

        staged_path = existing.payload_path
        record, was_running = await self.repository.request_cancel(
            job_id,
            owner_user_id=owner_user_id,
        )
        if record is None:
            return None

        if not was_running:
            safe_remove_file(staged_path)
            return record

        # Real backend cancellation: interrupt the live asyncio.Task immediately.
        active_task = self._running_tasks.get(job_id)
        if active_task is not None and not active_task.done():
            active_task.cancel()
            try:
                await asyncio.wait_for(
                    asyncio.shield(active_task),
                    timeout=2.0,
                )
            except (asyncio.CancelledError, asyncio.TimeoutError, Exception):
                pass

        refreshed = await self.repository.get(job_id, owner_user_id=owner_user_id)
        return refreshed or record

    async def _run_loop(self) -> None:
        """Continuously claim and execute queued ingestion jobs one at a time."""
        assert self._wake_event is not None
        while not self._stopping:
            try:
                job = await self.repository.claim_next_queued()
                if job is None:
                    self._wake_event.clear()
                    try:
                        await asyncio.wait_for(
                            self._wake_event.wait(),
                            timeout=self.poll_interval_seconds,
                        )
                    except asyncio.TimeoutError:
                        pass
                    continue

                job_task = asyncio.create_task(
                    self._execute_job(job),
                    name=f"ingestion-job-{job.id[:8]}",
                )
                self._running_tasks[job.id] = job_task
                try:
                    await job_task
                except asyncio.CancelledError:
                    # User cancellation is already handled inside _execute_job;
                    # only exit the outer loop if the worker itself is stopping.
                    if self._stopping:
                        raise
                finally:
                    self._running_tasks.pop(job.id, None)

            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.exception(
                    "IngestionJobWorker loop error (%s).",
                    type(exc).__name__,
                )
                await asyncio.sleep(self.poll_interval_seconds)

    async def _check_cancelled(self, job_id: str) -> None:
        """Raise CancelledError immediately if cancellation was requested."""
        if await self.repository.is_cancel_requested(job_id):
            raise asyncio.CancelledError()

    @staticmethod
    def _privacy_scope_for_visibility(
        visibility: DocumentVisibility,
    ) -> PrivacyScope:
        return (
            "public_or_shared"
            if visibility == "shared"
            else "private_local_only"
        )

    async def _execute_job(self, job: IngestionJobRecord) -> None:
        """Run all ingestion stages for one job with live DB progress updates."""
        metrics = IngestionMetrics(source_type=job.source_type)
        total_start = time.perf_counter()
        current_stage = "starting"
        payload_path = job.payload_path

        try:
            with ingestion_metrics_scope(metrics):
                await self._check_cancelled(job.id)

                if not payload_path or not Path(payload_path).is_file():
                    raise RuntimeError(
                        "Staged upload file is missing. Please re-upload the document."
                    )

                # ---- Stage 1: Extract PDF or normalize text/URL ----
                if job.source_type == "pdf":
                    current_stage = "extracting"
                    await self.repository.update_progress(
                        job.id,
                        stage=current_stage,
                        progress_current=0,
                        progress_total=1,
                        progress_percent=5,
                    )
                    metrics.file_size_bytes = Path(payload_path).stat().st_size

                    t0 = time.perf_counter()
                    text, pages_data = await asyncio.to_thread(
                        extract_text_from_pdf,
                        payload_path,
                    )
                    metrics.pdf_extract_seconds = time.perf_counter() - t0

                    if not text or not text.strip():
                        raise ValueError(
                            "No extractable text was found in the PDF."
                        )

                    metrics.page_count = len(pages_data)
                    metrics.char_count = len(text)
                    await self._check_cancelled(job.id)

                    # ---- Stage 2: Language detection ----
                    current_stage = "detecting_language"
                    await self.repository.update_progress(
                        job.id,
                        stage=current_stage,
                        progress_current=1,
                        progress_total=1,
                        progress_percent=12,
                    )
                    t0 = time.perf_counter()
                    source_language = await asyncio.to_thread(
                        detect_language,
                        text,
                    )
                    metrics.language_detect_seconds = time.perf_counter() - t0

                    normalized_content = NormalizedContent(
                        content=text,
                        source_type="pdf",
                        source=job.source_name,
                        task=job.task,
                        instruction=job.instruction,
                        source_language=source_language,
                        pages=pages_data,
                        user_id=job.owner_user_id,
                        visibility=job.visibility,
                    )
                else:
                    current_stage = "extracting"
                    await self.repository.update_progress(
                        job.id,
                        stage=current_stage,
                        progress_current=0,
                        progress_total=1,
                        progress_percent=10,
                    )
                    raw_payload = json.loads(
                        Path(payload_path).read_text(encoding="utf-8")
                    )
                    content_request = ContentRequest.model_validate(raw_payload)

                    t0 = time.perf_counter()
                    normalized_content = await normalize_content(content_request)
                    metrics.normalize_seconds = time.perf_counter() - t0

                    if not normalized_content.content.strip():
                        raise ValueError("No extractable content was found.")

                    normalized_content.user_id = job.owner_user_id
                    normalized_content.visibility = job.visibility
                    metrics.char_count = len(normalized_content.content)

                await self._check_cancelled(job.id)

                # ---- Stage 3: Security guardrail with live chunk progress ----
                current_stage = "guardrail"
                await self.repository.update_progress(
                    job.id,
                    stage=current_stage,
                    progress_current=0,
                    progress_total=0,
                    progress_percent=15,
                )

                async def _on_guardrail_progress(
                    completed: int,
                    total: int,
                ) -> None:
                    # Map guardrail segment progress into 15%..80% overall range.
                    pct = (
                        15 + int((completed / total) * 65)
                        if total > 0
                        else 15
                    )
                    await self.repository.update_progress(
                        job.id,
                        stage="guardrail",
                        progress_current=completed,
                        progress_total=total,
                        progress_percent=min(80, pct),
                    )

                guardrail = IngestionGuardrail()
                privacy_scope = self._privacy_scope_for_visibility(
                    normalized_content.visibility
                )
                with model_privacy_scope(privacy_scope):
                    with ingestion_progress_scope(_on_guardrail_progress):
                        await guardrail.verify_safe_document(
                            normalized_content.content
                        )

                await self._check_cancelled(job.id)

                # ---- Stage 4: Split, embed, and upsert into Qdrant ----
                current_stage = "embedding_and_indexing"
                await self.repository.update_progress(
                    job.id,
                    stage=current_stage,
                    progress_current=0,
                    progress_total=1,
                    progress_percent=85,
                )

                result = await self.ingestion_service.ingest(normalized_content)

                await self._check_cancelled(job.id)

                # ---- Stage 5: Completed ----
                await self.repository.mark_completed(
                    job.id,
                    chunks_created=result.chunks_created,
                )
                safe_remove_file(payload_path)

        except asyncio.CancelledError:
            metrics.status = "cancelled"
            metrics.error_stage = current_stage
            metrics.error_type = "CancelledError"

            if self._stopping and not await self.repository.is_cancel_requested(
                job.id
            ):
                # Server shutdown while running: keep staging file for retry.
                await self.repository.mark_failed(
                    job.id,
                    stage=current_stage,
                    error_message=(
                        "Interrupted by server shutdown. You can retry this job."
                    ),
                    clear_payload=False,
                )
            else:
                await self.repository.mark_cancelled(job.id)
                safe_remove_file(payload_path)
            raise

        except SecurityViolationError as exc:
            # Security rejections MUST NOT be retried to bypass guardrails.
            metrics.status = "blocked"
            metrics.guardrail_blocked = True
            metrics.error_stage = "guardrail"
            metrics.error_type = "SecurityViolationError"
            await self.repository.mark_failed(
                job.id,
                stage="guardrail",
                error_message=exc.message,
                clear_payload=True,
            )
            safe_remove_file(payload_path)

        except AppError as exc:
            metrics.status = "error"
            metrics.error_stage = current_stage
            metrics.error_type = type(exc).__name__
            await self.repository.mark_failed(
                job.id,
                stage=current_stage,
                error_message=exc.message,
                clear_payload=False,
            )

        except ValueError as exc:
            metrics.status = "error"
            metrics.error_stage = current_stage
            metrics.error_type = "ValueError"
            await self.repository.mark_failed(
                job.id,
                stage=current_stage,
                error_message=str(exc),
                clear_payload=False,
            )

        except Exception as exc:
            metrics.status = "error"
            metrics.error_stage = current_stage
            metrics.error_type = type(exc).__name__
            logger.exception(
                "Ingestion job %s failed during stage '%s' (%s).",
                job.id,
                current_stage,
                type(exc).__name__,
            )
            await self.repository.mark_failed(
                job.id,
                stage=current_stage,
                error_message=(
                    f"Ingestion failed during {current_stage} "
                    f"({type(exc).__name__}). You can retry this job."
                ),
                clear_payload=False,
            )

        finally:
            metrics.total_seconds = time.perf_counter() - total_start
            log_ingestion_metrics(logger, metrics)
