"""Admin-only document ingestion endpoints (synchronous and durable background jobs)."""

import json
import logging
import os
from pathlib import Path
import tempfile
import time
from typing import Annotated
from uuid import uuid4

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    UploadFile,
    status,
)

from app.auth.dependencies import require_admin
from app.auth.repository import UserRecord
from app.models.schemas import (
    DocumentIngestionRequest,
    DocumentIngestionResponse,
    DocumentVisibility,
    IngestionJobResponse,
    NormalizedContent,
    TaskName,
)
from app.providers.model_router import PrivacyScope, model_privacy_scope
from app.services.document_ingestion_service import DocumentIngestionService
from app.services.guardrail_service import (
    IngestionGuardrail,
    SecurityViolationError,
)
from app.services.ingestion_job_repository import IngestionJobRepository
from app.services.ingestion_job_worker import (
    IngestionJobWorker,
    job_record_to_response,
    safe_remove_file,
)
from app.services.ingestion_metrics import (
    IngestionMetrics,
    ingestion_metrics_scope,
    log_ingestion_metrics,
)
from app.services.input_service import normalize_content
from app.services.language_service import detect_language
from app.services.pdf_service import extract_text_from_pdf


router = APIRouter(prefix="/api/v1/documents", tags=["documents"])
logger = logging.getLogger(__name__)

MAX_PDF_SIZE_BYTES = 20 * 1024 * 1024
UPLOAD_CHUNK_SIZE_BYTES = 1024 * 1024


def get_document_ingestion_service(
    request: Request,
) -> DocumentIngestionService:
    """Return the application-wide document ingestion service."""
    return request.app.state.document_ingestion_service


def get_ingestion_job_repository(
    request: Request,
) -> IngestionJobRepository:
    """Return the application-wide durable ingestion job repository."""
    repo = getattr(request.app.state, "ingestion_job_repository", None)
    if repo is None:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Ingestion job repository is not initialized.",
        )
    return repo


def get_ingestion_job_worker(
    request: Request,
) -> IngestionJobWorker:
    """Return the application-wide background ingestion job worker."""
    worker = getattr(request.app.state, "ingestion_job_worker", None)
    if worker is None:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Ingestion job worker is not initialized.",
        )
    return worker


def _privacy_scope_for_visibility(
    visibility: DocumentVisibility,
) -> PrivacyScope:
    """Map document visibility to the ModelRouter privacy boundary."""
    return "public_or_shared" if visibility == "shared" else "private_local_only"


# ------------------------------------------------------------------ #
# Synchronous ingestion endpoints (preserved for compatibility)      #
# ------------------------------------------------------------------ #


@router.post("/ingest", response_model=DocumentIngestionResponse)
async def ingest_content_endpoint(
    content_request: DocumentIngestionRequest,
    ingestion_service: Annotated[
        DocumentIngestionService,
        Depends(get_document_ingestion_service),
    ],
    admin_user: UserRecord = Depends(require_admin),
) -> DocumentIngestionResponse:
    """Ingest text or URL content synchronously into Qdrant (admin-only)."""
    metrics = IngestionMetrics(
        source_type="url" if content_request.url is not None else "text",
    )
    total_start = time.perf_counter()

    with ingestion_metrics_scope(metrics):
        try:
            normalize_start = time.perf_counter()
            normalized_content = await normalize_content(content_request)
            metrics.normalize_seconds = time.perf_counter() - normalize_start
            normalized_content.user_id = admin_user["id"]
            normalized_content.visibility = content_request.visibility

            if not normalized_content.content.strip():
                metrics.status = "rejected"
                metrics.error_stage = "validation"
                metrics.error_type = "HTTP_422"
                raise HTTPException(
                    status_code=422,
                    detail="No extractable content was found.",
                )

            metrics.char_count = len(normalized_content.content)

            guardrail = IngestionGuardrail()
            doc_privacy_scope = _privacy_scope_for_visibility(
                normalized_content.visibility
            )
            try:
                with model_privacy_scope(doc_privacy_scope):
                    await guardrail.verify_safe_document(
                        normalized_content.content
                    )
            except SecurityViolationError as exc:
                metrics.status = "blocked"
                metrics.guardrail_blocked = True
                metrics.error_stage = "guardrail"
                metrics.error_type = "SecurityViolationError"
                raise HTTPException(
                    status_code=400,
                    detail=exc.message,
                ) from exc

            return await ingestion_service.ingest(normalized_content)

        except HTTPException as exc:
            if metrics.status == "ok":
                metrics.status = "rejected"
                metrics.error_type = f"HTTP_{exc.status_code}"
            raise
        except Exception as exc:
            if metrics.status == "ok":
                metrics.status = "error"
                metrics.error_type = type(exc).__name__
            raise
        finally:
            metrics.total_seconds = time.perf_counter() - total_start
            log_ingestion_metrics(logger, metrics)


@router.post("/ingest-pdf", response_model=DocumentIngestionResponse)
async def ingest_pdf_endpoint(
    ingestion_service: Annotated[
        DocumentIngestionService,
        Depends(get_document_ingestion_service),
    ],
    file: UploadFile = File(...),
    visibility: DocumentVisibility = Form(default="private"),
    task: TaskName | None = Form(default=None),
    instruction: str | None = Form(default=None),
    admin_user: UserRecord = Depends(require_admin),
) -> DocumentIngestionResponse:
    """Ingest a PDF document synchronously into Qdrant (admin-only)."""
    metrics = IngestionMetrics(source_type="pdf")
    total_start = time.perf_counter()
    temp_path: str | None = None

    with ingestion_metrics_scope(metrics):
        try:
            suffix = Path(file.filename or "").suffix.lower()
            if suffix != ".pdf":
                metrics.status = "rejected"
                metrics.error_stage = "validation"
                metrics.error_type = "HTTP_415"
                raise HTTPException(
                    status_code=415,
                    detail="Only PDF files are supported.",
                )

            total_bytes = 0
            with tempfile.NamedTemporaryFile(
                suffix=".pdf",
                delete=False,
            ) as temp_file:
                temp_path = temp_file.name
                while True:
                    chunk = await file.read(UPLOAD_CHUNK_SIZE_BYTES)
                    if not chunk:
                        break
                    total_bytes += len(chunk)
                    if total_bytes > MAX_PDF_SIZE_BYTES:
                        metrics.file_size_bytes = total_bytes
                        metrics.status = "rejected"
                        metrics.error_stage = "validation"
                        metrics.error_type = "HTTP_413"
                        raise HTTPException(
                            status_code=413,
                            detail="The PDF exceeds the maximum allowed size of 20 MiB.",
                        )
                    temp_file.write(chunk)

            metrics.file_size_bytes = total_bytes

            extract_start = time.perf_counter()
            text, pages_data = extract_text_from_pdf(temp_path)
            metrics.pdf_extract_seconds = time.perf_counter() - extract_start

            if not text or not text.strip():
                metrics.status = "rejected"
                metrics.error_stage = "pdf_extract"
                metrics.error_type = "HTTP_422"
                raise HTTPException(
                    status_code=422,
                    detail="No extractable text was found in the PDF.",
                )

            metrics.page_count = len(pages_data)
            metrics.char_count = len(text)

            lang_start = time.perf_counter()
            source_language = detect_language(text)
            metrics.language_detect_seconds = time.perf_counter() - lang_start

            normalized_content = NormalizedContent(
                content=text,
                source_type="pdf",
                source=Path(file.filename).name,
                task=task,
                instruction=(
                    instruction.strip()
                    if instruction and instruction.strip()
                    else None
                ),
                source_language=source_language,
                pages=pages_data,
                user_id=admin_user["id"],
                visibility=visibility,
            )

            guardrail = IngestionGuardrail()
            doc_privacy_scope = _privacy_scope_for_visibility(
                normalized_content.visibility
            )
            try:
                with model_privacy_scope(doc_privacy_scope):
                    await guardrail.verify_safe_document(
                        normalized_content.content
                    )
            except SecurityViolationError as exc:
                metrics.status = "blocked"
                metrics.guardrail_blocked = True
                metrics.error_stage = "guardrail"
                metrics.error_type = "SecurityViolationError"
                raise HTTPException(
                    status_code=400,
                    detail=exc.message,
                ) from exc

            return await ingestion_service.ingest(normalized_content)

        except HTTPException as exc:
            if metrics.status == "ok":
                metrics.status = "rejected"
                metrics.error_type = f"HTTP_{exc.status_code}"
            raise
        except Exception as exc:
            if metrics.status == "ok":
                metrics.status = "error"
                metrics.error_type = type(exc).__name__
            raise
        finally:
            metrics.total_seconds = time.perf_counter() - total_start
            log_ingestion_metrics(logger, metrics)
            await file.close()
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)


# ------------------------------------------------------------------ #
# Durable background ingestion job endpoints (admin-only)            #
# ------------------------------------------------------------------ #


@router.post(
    "/jobs/ingest",
    response_model=IngestionJobResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def enqueue_content_ingestion_job(
    content_request: DocumentIngestionRequest,
    job_repo: Annotated[
        IngestionJobRepository,
        Depends(get_ingestion_job_repository),
    ],
    worker: Annotated[
        IngestionJobWorker,
        Depends(get_ingestion_job_worker),
    ],
    admin_user: UserRecord = Depends(require_admin),
) -> IngestionJobResponse:
    """Queue a durable text or URL ingestion job and return immediately."""
    job_id = str(uuid4())
    source_type = "url" if content_request.url is not None else "text"
    source_name = (
        str(content_request.url)
        if content_request.url is not None
        else content_request.source
    )

    staging_path = worker.build_staging_path(job_id, ".json")
    payload_dict = content_request.model_dump(
        mode="json",
        exclude={"visibility"},
    )
    staging_path.write_text(
        json.dumps(payload_dict, ensure_ascii=False),
        encoding="utf-8",
    )

    try:
        record = await job_repo.create(
            job_id=job_id,
            owner_user_id=admin_user["id"],
            source_type=source_type,
            source_name=source_name,
            visibility=content_request.visibility,
            payload_path=str(staging_path),
            task=content_request.task,
            instruction=content_request.instruction,
        )
    except Exception:
        safe_remove_file(str(staging_path))
        raise

    worker.notify_new_job()
    return job_record_to_response(record)


@router.post(
    "/jobs/ingest-pdf",
    response_model=IngestionJobResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def enqueue_pdf_ingestion_job(
    job_repo: Annotated[
        IngestionJobRepository,
        Depends(get_ingestion_job_repository),
    ],
    worker: Annotated[
        IngestionJobWorker,
        Depends(get_ingestion_job_worker),
    ],
    file: UploadFile = File(...),
    visibility: DocumentVisibility = Form(default="private"),
    task: TaskName | None = Form(default=None),
    instruction: str | None = Form(default=None),
    admin_user: UserRecord = Depends(require_admin),
) -> IngestionJobResponse:
    """Stream and validate a PDF, persist a durable job, and return immediately."""
    filename = Path(file.filename or "").name
    if Path(filename).suffix.lower() != ".pdf":
        await file.close()
        raise HTTPException(
            status_code=415,
            detail="Only PDF files are supported.",
        )

    job_id = str(uuid4())
    staging_path = worker.build_staging_path(job_id, ".pdf")
    total_bytes = 0

    try:
        with open(staging_path, "wb") as out_file:
            while True:
                chunk = await file.read(UPLOAD_CHUNK_SIZE_BYTES)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > MAX_PDF_SIZE_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail="The PDF exceeds the maximum allowed size of 20 MiB.",
                    )
                out_file.write(chunk)

        if total_bytes == 0:
            raise HTTPException(
                status_code=422,
                detail="The uploaded PDF is empty.",
            )

        record = await job_repo.create(
            job_id=job_id,
            owner_user_id=admin_user["id"],
            source_type="pdf",
            source_name=filename,
            visibility=visibility,
            payload_path=str(staging_path),
            task=task,
            instruction=(
                instruction.strip()
                if instruction and instruction.strip()
                else None
            ),
        )
    except Exception:
        safe_remove_file(str(staging_path))
        raise
    finally:
        await file.close()

    worker.notify_new_job()
    return job_record_to_response(record)


@router.get("/jobs", response_model=list[IngestionJobResponse])
async def list_ingestion_jobs(
    job_repo: Annotated[
        IngestionJobRepository,
        Depends(get_ingestion_job_repository),
    ],
    status_filter: str | None = Query(default=None, alias="status"),
    limit: int = Query(default=25, ge=1, le=100),
    admin_user: UserRecord = Depends(require_admin),
) -> list[IngestionJobResponse]:
    """List durable ingestion jobs created by the authenticated administrator."""
    try:
        records = await job_repo.list_for_owner(
            admin_user["id"],
            status=status_filter,
            limit=limit,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    return [job_record_to_response(record) for record in records]


@router.get("/jobs/{job_id}", response_model=IngestionJobResponse)
async def get_ingestion_job(
    job_id: str,
    job_repo: Annotated[
        IngestionJobRepository,
        Depends(get_ingestion_job_repository),
    ],
    admin_user: UserRecord = Depends(require_admin),
) -> IngestionJobResponse:
    """Return the latest durable status and progress for one ingestion job."""
    record = await job_repo.get(job_id, owner_user_id=admin_user["id"])
    if record is None:
        raise HTTPException(
            status_code=404,
            detail="Ingestion job not found.",
        )
    return job_record_to_response(record)


@router.post("/jobs/{job_id}/cancel", response_model=IngestionJobResponse)
async def cancel_ingestion_job(
    job_id: str,
    worker: Annotated[
        IngestionJobWorker,
        Depends(get_ingestion_job_worker),
    ],
    admin_user: UserRecord = Depends(require_admin),
) -> IngestionJobResponse:
    """Cancel a queued or running ingestion job in the backend."""
    try:
        record = await worker.cancel_job(
            job_id,
            owner_user_id=admin_user["id"],
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=409,
            detail=str(exc),
        ) from exc

    if record is None:
        raise HTTPException(
            status_code=404,
            detail="Ingestion job not found.",
        )

    return job_record_to_response(record)


@router.post("/jobs/{job_id}/retry", response_model=IngestionJobResponse)
async def retry_ingestion_job(
    job_id: str,
    job_repo: Annotated[
        IngestionJobRepository,
        Depends(get_ingestion_job_repository),
    ],
    worker: Annotated[
        IngestionJobWorker,
        Depends(get_ingestion_job_worker),
    ],
    admin_user: UserRecord = Depends(require_admin),
) -> IngestionJobResponse:
    """Re-queue a failed job whose staged file is still available."""
    existing = await job_repo.get(job_id, owner_user_id=admin_user["id"])
    if existing is None:
        raise HTTPException(
            status_code=404,
            detail="Ingestion job not found.",
        )

    if not existing.payload_path or not Path(existing.payload_path).is_file():
        raise HTTPException(
            status_code=409,
            detail=(
                "This job cannot be retried because its staging file is no "
                "longer available (security-blocked or already cleaned up)."
            ),
        )

    try:
        record = await job_repo.requeue_for_retry(
            job_id,
            owner_user_id=admin_user["id"],
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=409,
            detail=str(exc),
        ) from exc

    if record is None:
        raise HTTPException(
            status_code=404,
            detail="Ingestion job not found.",
        )

    worker.notify_new_job()
    return job_record_to_response(record)
