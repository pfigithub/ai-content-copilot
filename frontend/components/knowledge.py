"""Admin document ingestion interface backed by durable PostgreSQL jobs."""

import streamlit as st

try:
    from streamlit_autorefresh import st_autorefresh
except ImportError:
    # Auto-refresh is optional; fall back to manual refresh when absent.
    st_autorefresh = None

from frontend.api_client import get, post, show_error
from frontend.auth import is_admin
from frontend.config import (
    INGEST_JOBS,
    INGEST_JOB_CONTENT,
    INGEST_JOB_PDF,
)


MAX_PDF_SIZE_BYTES = 20 * 1024 * 1024
# Enqueueing only streams the file and creates the DB row, so it returns quickly.
ENQUEUE_TIMEOUT = (10, 60)
JOB_POLL_INTERVAL_MS = 3000

_VISIBILITY_OPTIONS = {
    "shared": "🌐 Shared (accessible to all approved users)",
    "private": "🔒 Private (accessible only to me)",
}

_STATUS_BADGES = {
    "queued": "⏳ Queued",
    "running": "⚙️ Running",
    "completed": "✅ Completed",
    "failed": "❌ Failed",
    "cancelled": "🚫 Cancelled",
}

_STAGE_LABELS = {
    "queued": "Waiting in queue",
    "starting": "Starting worker",
    "extracting": "Extracting text",
    "detecting_language": "Detecting language",
    "guardrail": "Security guardrail scan",
    "embedding_and_indexing": "Generating embeddings & indexing in Qdrant",
    "completed": "Completed",
    "cancelled": "Cancelled",
    "failed": "Failed",
}


def _select_visibility(key: str) -> str:
    """Render an explicit shared/private scope selector for admin uploads."""
    return st.radio(
        "Document Visibility",
        options=["shared", "private"],
        format_func=lambda value: _VISIBILITY_OPTIONS[value],
        horizontal=True,
        key=key,
    )


def _handle_enqueue_response(response) -> None:
    """Handle a 202 Accepted durable job submission and refresh the jobs table."""
    if not response.ok:
        show_error(response)
        return

    try:
        job = response.json()
    except ValueError:
        st.error("The server returned an invalid job response.")
        return

    if not isinstance(job, dict) or not job.get("job_id"):
        st.error("The server returned an unexpected job payload.")
        return

    source = job.get("source") or "Unnamed source"
    visibility = job.get("visibility", "private")
    st.session_state["_knowledge_flash"] = (
        f"Queued `{source}` (`{visibility}`) as job `{job['job_id'][:8]}…`. "
        "You can track progress, cancel, or refresh the page safely below."
    )
    st.rerun()


def _render_pdf_upload() -> None:
    """Enqueue a PDF for durable background ingestion."""
    st.markdown("#### Upload PDF")

    st.caption(
        "PDFs are queued in PostgreSQL and processed in the background "
        "(extraction, security guardrail, chunking, embeddings, and Qdrant). "
        "Refreshing or leaving this page will not interrupt the job."
    )

    with st.form("knowledge_pdf_form"):
        visibility = _select_visibility(key="knowledge_pdf_visibility")
        uploaded_file = st.file_uploader(
            "Choose a PDF document",
            type=["pdf"],
            accept_multiple_files=False,
        )

        submitted = st.form_submit_button(
            "📥 Queue PDF for Indexing",
            use_container_width=True,
        )

    if not submitted:
        return

    if uploaded_file is None:
        st.warning("Please select a PDF first.")
        return

    file_bytes = uploaded_file.getvalue()

    if not file_bytes:
        st.warning("The uploaded file is empty.")
        return

    if len(file_bytes) > MAX_PDF_SIZE_BYTES:
        st.error("The maximum supported PDF size is 20 MiB.")
        return

    files = {
        "file": (
            uploaded_file.name,
            file_bytes,
            "application/pdf",
        )
    }

    with st.spinner("Uploading PDF to ingestion queue..."):
        response = post(
            INGEST_JOB_PDF,
            files=files,
            data={"visibility": visibility},
            timeout=ENQUEUE_TIMEOUT,
        )

    _handle_enqueue_response(response)


def _render_text_upload() -> None:
    """Enqueue plain text for durable background ingestion."""
    st.markdown("#### Add Text")

    with st.form("knowledge_text_form"):
        visibility = _select_visibility(key="knowledge_text_visibility")
        source_name = st.text_input(
            "Source name (optional)",
            placeholder="Example: Company Research Guidelines",
        )

        text_content = st.text_area(
            "Document content",
            height=220,
            placeholder="Paste your notes, research, or document content...",
        )

        submitted = st.form_submit_button(
            "📥 Queue Text for Indexing",
            use_container_width=True,
        )

    if not submitted:
        return

    if not text_content.strip():
        st.warning("Please provide some text.")
        return

    payload = {
        "text": text_content.strip(),
        "visibility": visibility,
    }

    if source_name.strip():
        payload["source"] = source_name.strip()

    with st.spinner("Adding text to ingestion queue..."):
        response = post(
            INGEST_JOB_CONTENT,
            json=payload,
            timeout=ENQUEUE_TIMEOUT,
        )

    _handle_enqueue_response(response)


def _render_url_import() -> None:
    """Enqueue an external URL for durable background ingestion."""
    st.markdown("#### Import from URL")

    st.caption(
        "The backend fetches and validates the URL, scans its content, "
        "and indexes it in Qdrant in the background."
    )

    with st.form("knowledge_url_form"):
        visibility = _select_visibility(key="knowledge_url_visibility")
        url = st.text_input(
            "Article or document URL",
            placeholder="https://example.com/research-article",
        )

        submitted = st.form_submit_button(
            "🌐 Queue URL for Indexing",
            use_container_width=True,
        )

    if not submitted:
        return

    if not url.strip():
        st.warning("Please provide a URL.")
        return

    with st.spinner("Adding URL to ingestion queue..."):
        response = post(
            INGEST_JOB_CONTENT,
            json={
                "url": url.strip(),
                "visibility": visibility,
            },
            timeout=ENQUEUE_TIMEOUT,
        )

    _handle_enqueue_response(response)


def _format_stage_text(job: dict) -> str:
    """Build a human-readable stage string including guardrail segment counts."""
    stage = job.get("stage") or "queued"
    label = _STAGE_LABELS.get(stage, stage)
    current = job.get("progress_current", 0)
    total = job.get("progress_total", 0)

    if stage == "guardrail" and total > 0:
        return f"{label} ({current}/{total} segments)"
    return label


def _format_timestamp(raw: str | None) -> str:
    """Format an ISO-8601 timestamp into a compact readable string."""
    if not raw or not isinstance(raw, str):
        return "—"
    return raw[:19].replace("T", " ")


def _render_job_card(job: dict) -> None:
    """Render status, progress bar, error details, and Cancel/Retry controls."""
    job_id = job["job_id"]
    status = job.get("status", "queued")
    badge = _STATUS_BADGES.get(status, status)
    source = job.get("source") or "Unnamed source"
    source_type = job.get("source_type", "text").upper()
    visibility = job.get("visibility", "private")
    vis_badge = "🌐 shared" if visibility == "shared" else "🔒 private"
    percent = max(0, min(100, int(job.get("progress_percent", 0))))
    cancel_requested = bool(job.get("cancel_requested", False))
    can_retry = bool(job.get("can_retry", False))

    with st.container(border=True):
        info_col, action_col = st.columns([4, 1])

        with info_col:
            st.markdown(
                f"**{source}** · `{source_type}` · {vis_badge} · **{badge}**"
            )
            st.caption(
                f"Job `{job_id[:8]}…` · Stage: **{_format_stage_text(job)}** · "
                f"Created: `{_format_timestamp(job.get('created_at'))}`"
            )

            if status in ("queued", "running"):
                st.progress(percent / 100.0, text=f"{percent}%")
                if cancel_requested:
                    st.caption("⏳ Cancellation requested — stopping backend worker...")
            elif status == "completed":
                chunks = job.get("chunks_created", 0)
                st.caption(
                    f"Indexed **{chunks}** chunks · "
                    f"Finished: `{_format_timestamp(job.get('finished_at'))}`"
                )
            elif status == "failed":
                err = job.get("error_message") or "Ingestion failed."
                st.error(err)
            elif status == "cancelled":
                st.caption(
                    f"Cancelled at `{_format_timestamp(job.get('finished_at'))}`."
                )

        with action_col:
            if status in ("queued", "running"):
                if st.button(
                    "🛑 Cancel",
                    key=f"cancel_job_{job_id}",
                    disabled=cancel_requested,
                    use_container_width=True,
                ):
                    resp = post(f"{INGEST_JOBS}/{job_id}/cancel")
                    if resp.ok:
                        st.session_state["_knowledge_flash"] = (
                            f"Cancellation requested for job `{job_id[:8]}…`."
                        )
                        st.rerun()
                    else:
                        show_error(resp)

            elif can_retry:
                if st.button(
                    "🔁 Retry",
                    key=f"retry_job_{job_id}",
                    use_container_width=True,
                ):
                    resp = post(f"{INGEST_JOBS}/{job_id}/retry")
                    if resp.ok:
                        st.session_state["_knowledge_flash"] = (
                            f"Re-queued job `{job_id[:8]}…` for retry."
                        )
                        st.rerun()
                    else:
                        show_error(resp)


def _render_jobs_panel() -> None:
    """Display durable ingestion jobs from PostgreSQL with live polling."""
    st.markdown("#### 📋 Ingestion Jobs (Persistent Queue)")

    response = get(INGEST_JOBS, params={"limit": 20})
    if not response.ok:
        show_error(response)
        return

    try:
        jobs = response.json()
    except ValueError:
        st.error("Could not decode ingestion job list.")
        return

    if not isinstance(jobs, list):
        st.error("Unexpected job list format from server.")
        return

    has_active_jobs = any(
        job.get("status") in ("queued", "running") for job in jobs
    )

    ctrl_col1, ctrl_col2 = st.columns([1, 3])
    with ctrl_col1:
        if st.button("🔄 Refresh Jobs", key="refresh_ingestion_jobs"):
            st.rerun()

    with ctrl_col2:
        auto_poll = False
        if st_autorefresh is not None and has_active_jobs:
            auto_poll = st.checkbox(
                "Auto-refresh active jobs every 3s",
                value=True,
                key="knowledge_auto_poll",
            )

    if auto_poll and has_active_jobs and st_autorefresh is not None:
        st_autorefresh(
            interval=JOB_POLL_INTERVAL_MS,
            key="knowledge_jobs_autorefresh",
        )

    if not jobs:
        st.info("No background ingestion jobs yet.")
        return

    for job in jobs:
        _render_job_card(job)


def render() -> None:
    """Render the admin knowledge-base ingestion interface and durable job queue."""
    if not is_admin():
        st.warning("Only administrators can upload knowledge-base documents.")
        return

    st.markdown("#### 📚 Knowledge Base Management")

    st.caption(
        "Upload shared documents for all approved users, or private "
        "documents accessible only to your administrator account."
    )

    flash = st.session_state.pop("_knowledge_flash", None)
    if flash:
        st.success(flash)

    st.info(
        "Indexed content is stored separately from temporary "
        "Summarize, Analyze, and Ideas processing."
    )

    pdf_tab, text_tab, url_tab = st.tabs(
        ["📄 PDF", "📝 Text", "🌐 URL"]
    )

    with pdf_tab:
        _render_pdf_upload()

    with text_tab:
        _render_text_upload()

    with url_tab:
        _render_url_import()

    st.divider()
    _render_jobs_panel()
