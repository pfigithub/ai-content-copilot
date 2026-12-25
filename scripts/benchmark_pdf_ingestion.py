"""Measure each stage of PDF document ingestion in an isolated collection.

Logs timings, counts, and error class names only — never document text
or API secrets. Creates a disposable Qdrant collection for the benchmark
and deletes it before exit.

Usage:
    python scripts/benchmark_pdf_ingestion.py --pdf "path/to/document.pdf" --visibility shared
    python scripts/benchmark_pdf_ingestion.py --pdf "path/to/document.pdf" --visibility private
"""

import argparse
import asyncio
import json
import logging
import os
from pathlib import Path
import sys
import time
from uuid import uuid4

# Allow direct execution from project root without PYTHONPATH tweaks.
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from app.config import settings
from app.models.schemas import NormalizedContent
from app.providers.model_router import PrivacyScope, model_privacy_scope
from app.retrieval.qdrant_store import QdrantStore
from app.services.document_ingestion_service import DocumentIngestionService
from app.services.guardrail_service import (
    IngestionGuardrail,
    SecurityViolationError,
)
from app.services.ingestion_metrics import (
    IngestionMetrics,
    ingestion_metrics_scope,
)
from app.services.language_service import detect_language
from app.services.pdf_service import extract_text_from_pdf


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("benchmark_pdf_ingestion")


def _print_report(
    metrics: IngestionMetrics,
    detected_language: str | None,
    guardrail_outcome: str,
    visibility: str,
    guardrail_stats: dict | None,
) -> None:
    """Print a clean, content-free phase timing report."""
    safe_data = metrics.to_safe_dict()
    timings = safe_data["timings_seconds"]
    total = timings["total"] or 0.0
    providers_used = (
        ", ".join(guardrail_stats.get("providers_used", []))
        if guardrail_stats
        else "unknown"
    )
    debatched = (
        guardrail_stats.get("debatched_fallback_used", False)
        if guardrail_stats
        else False
    )

    def _pct(seconds: float | None) -> str:
        if seconds is None or total <= 0:
            return "n/a"
        return f"{(seconds / total) * 100:5.1f}%"

    print("\n" + "=" * 76)
    print("PHASE 4 — PDF INGESTION PERFORMANCE REPORT")
    print("=" * 76)
    print(f"Document visibility   : {visibility}")
    print(f"File size (bytes)     : {safe_data['file_size_bytes']:,}")
    print(f"Pages extracted       : {safe_data['page_count']}")
    print(f"Characters extracted  : {safe_data['char_count']:,}")
    print(f"Detected language     : {detected_language or 'unknown'}")
    print(f"Chunks created        : {safe_data['chunk_count']:,}")
    print(f"Guardrail outcome     : {guardrail_outcome}")
    print(f"Guardrail providers   : {providers_used or 'none'}")
    print(f"De-batched fallback   : {debatched}")
    print(
        f"Guardrail calls       : "
        f"{safe_data['guardrail']['model_calls']} calls covering "
        f"{safe_data['guardrail']['chunks_total']} segments (100% coverage)"
    )
    print(
        f"Embedding calls       : "
        f"{safe_data['embedding']['calls']} batches "
        f"({safe_data['embedding']['texts_count']} texts, "
        f"batch_size={settings.ingestion_embedding_batch_size})"
    )
    print("-" * 76)
    print(f"{'Stage':<24} {'Duration (s)':>14} {'Share':>10}")
    print("-" * 76)

    stages = [
        ("1. PDF extraction", timings["pdf_extract"]),
        ("2. Language detection", timings["language_detect"]),
        ("3. IngestionGuardrail", timings["guardrail"]),
        ("4. Document splitting", timings["split"]),
        ("5. Embedding (Ollama)", timings["embedding"]),
        ("6. Qdrant upsert", timings["qdrant_upsert"]),
        ("7. Qdrant cleanup", timings["qdrant_cleanup"]),
    ]

    for label, seconds in stages:
        val = f"{seconds:.4f}" if seconds is not None else "n/a"
        print(f"{label:<24} {val:>14} {_pct(seconds):>10}")

    print("-" * 76)
    print(f"{'TOTAL':<24} {total:>14.4f} {'100.0%':>10}")
    print("=" * 76)

    if safe_data["error"]:
        print(f"Error recorded        : {json.dumps(safe_data['error'])}")

    print("\nStructured JSON summary:")
    print(json.dumps(safe_data, indent=2, ensure_ascii=True))


async def run_benchmark(
    pdf_path: Path,
    visibility: str,
    keep_collection: bool,
) -> int:
    """Run all ingestion stages against a disposable Qdrant collection."""
    if os.getenv("APP_ENV", "").strip().lower() == "test":
        logger.error(
            "APP_ENV=test bypasses IngestionGuardrail. Unset APP_ENV before "
            "running a real performance benchmark."
        )
        return 2

    if not pdf_path.is_file():
        logger.error("PDF file does not exist.")
        return 2

    temp_collection = f"diag_bench_{uuid4().hex[:10]}"
    store = QdrantStore(collection_name=temp_collection)
    ingestion_service = DocumentIngestionService(store=store)

    metrics = IngestionMetrics(
        source_type="pdf",
        file_size_bytes=pdf_path.stat().st_size,
    )
    detected_language: str | None = None
    guardrail_outcome = "not_run"
    guardrail_stats: dict | None = None

    privacy_scope: PrivacyScope = (
        "public_or_shared" if visibility == "shared" else "private_local_only"
    )
    total_start = time.perf_counter()

    try:
        with ingestion_metrics_scope(metrics):
            # 1. PDF extraction (existing extractor, unmodified)
            logger.info("Stage 1/5: Extracting text from PDF...")
            t0 = time.perf_counter()
            text, pages_data = extract_text_from_pdf(pdf_path)
            metrics.pdf_extract_seconds = time.perf_counter() - t0
            metrics.page_count = len(pages_data)
            metrics.char_count = len(text)
            logger.info(
                "PDF extracted: pages=%d chars=%d (%.2fs)",
                metrics.page_count,
                metrics.char_count,
                metrics.pdf_extract_seconds,
            )

            # 2. Language detection (bounded start/middle/end sample)
            logger.info("Stage 2/5: Detecting language...")
            t0 = time.perf_counter()
            detected_language = detect_language(text)
            metrics.language_detect_seconds = time.perf_counter() - t0
            logger.info(
                "Language detected: %s (%.4fs)",
                detected_language,
                metrics.language_detect_seconds,
            )

            # 3. IngestionGuardrail (routed via ModelRouter with privacy scope)
            logger.info(
                "Stage 3/5: Running IngestionGuardrail "
                "(visibility=%s, privacy_scope=%s)...",
                visibility,
                privacy_scope,
            )
            guardrail = IngestionGuardrail()
            try:
                with model_privacy_scope(privacy_scope):
                    await guardrail.verify_safe_document(text)
                guardrail_outcome = "passed"
            except SecurityViolationError:
                guardrail_outcome = "blocked"
                logger.warning(
                    "Guardrail blocked document; continuing into disposable "
                    "benchmark collection solely to measure embedding and Qdrant."
                )
            except Exception as exc:
                guardrail_outcome = f"error:{type(exc).__name__}"
                logger.warning(
                    "Guardrail raised %s; continuing into disposable "
                    "benchmark collection solely to measure embedding and Qdrant.",
                    type(exc).__name__,
                )
            finally:
                guardrail_stats = guardrail.last_run_stats

            # 4 & 5. Splitting + Embedding + Qdrant upsert + stale cleanup
            logger.info(
                "Stage 4-5/5: Splitting, embedding (%s, batch=%d), and upserting "
                "into temporary collection '%s'...",
                settings.ollama_embedding_model,
                settings.ingestion_embedding_batch_size,
                temp_collection,
            )
            normalized = NormalizedContent(
                content=text,
                source_type="pdf",
                source="benchmark-document.pdf",
                source_language=detected_language,
                pages=pages_data,
                user_id="benchmark_diag_user",
                visibility=visibility,
            )
            await ingestion_service.ingest(normalized)

        metrics.total_seconds = time.perf_counter() - total_start
        _print_report(
            metrics,
            detected_language,
            guardrail_outcome,
            visibility,
            guardrail_stats,
        )
        return 0

    except Exception as exc:
        metrics.total_seconds = time.perf_counter() - total_start
        if metrics.status == "ok":
            metrics.status = "error"
            metrics.error_type = type(exc).__name__
        logger.error("Benchmark aborted with %s.", type(exc).__name__)
        _print_report(
            metrics,
            detected_language,
            guardrail_outcome,
            visibility,
            guardrail_stats,
        )
        return 1

    finally:
        if not keep_collection:
            try:
                if store.client.collection_exists(
                    collection_name=temp_collection
                ):
                    store.client.delete_collection(
                        collection_name=temp_collection
                    )
                    logger.info(
                        "Deleted temporary Qdrant collection '%s'.",
                        temp_collection,
                    )
            except Exception as exc:
                logger.warning(
                    "Could not delete temporary collection '%s' (%s).",
                    temp_collection,
                    type(exc).__name__,
                )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark PDF ingestion stages in an isolated Qdrant collection."
    )
    parser.add_argument(
        "--pdf",
        required=True,
        help="Path to the PDF file to benchmark.",
    )
    parser.add_argument(
        "--visibility",
        choices=["shared", "private"],
        default="shared",
        help="Document visibility to test ('shared' uses cloud batching; 'private' stays local).",
    )
    parser.add_argument(
        "--keep-collection",
        action="store_true",
        help="Keep the temporary benchmark collection instead of deleting it.",
    )
    args = parser.parse_args()
    return asyncio.run(
        run_benchmark(
            pdf_path=Path(args.pdf),
            visibility=args.visibility,
            keep_collection=args.keep_collection,
        )
    )


if __name__ == "__main__":
    sys.exit(main())
