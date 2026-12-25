"""Admin-only document ingestion endpoints with performance and privacy controls."""

import logging
import os
import tempfile
import time
from pathlib import Path
from typing import Annotated

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Request,
    UploadFile,
)

from app.auth.dependencies import require_admin
from app.auth.repository import UserRecord
from app.models.schemas import (
    DocumentIngestionRequest,
    DocumentIngestionResponse,
    DocumentVisibility,
    NormalizedContent,
    TaskName,
)
from app.providers.model_router import PrivacyScope, model_privacy_scope
from app.services.document_ingestion_service import DocumentIngestionService
from app.services.guardrail_service import (
    IngestionGuardrail,
    SecurityViolationError,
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


def _privacy_scope_for_visibility(
    visibility: DocumentVisibility,
) -> PrivacyScope:
    """Map document visibility to the ModelRouter privacy boundary.

    Private documents MUST remain local-only so confidential content never
    leaves the machine for free-tier cloud inference.
    """
    return "public_or_shared" if visibility == "shared" else "private_local_only"


@router.post("/ingest", response_model=DocumentIngestionResponse)
async def ingest_content_endpoint(
    content_request: DocumentIngestionRequest,
    ingestion_service: Annotated[
        DocumentIngestionService,
        Depends(get_document_ingestion_service),
    ],
    admin_user: UserRecord = Depends(require_admin),
) -> DocumentIngestionResponse:
    """Ingest text or URL content into Qdrant (admin-only)."""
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
    """Ingest a PDF document into Qdrant (admin-only)."""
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
