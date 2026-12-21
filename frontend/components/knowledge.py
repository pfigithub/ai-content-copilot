"""Admin document ingestion interface for shared and private knowledge bases."""

import streamlit as st

from frontend.api_client import post, show_error
from frontend.auth import is_admin
from frontend.config import INGEST_CONTENT, INGEST_PDF


MAX_PDF_SIZE_BYTES = 20 * 1024 * 1024
UPLOAD_TIMEOUT = (10, 300)

_VISIBILITY_OPTIONS = {
    "shared": "🌐 Shared (accessible to all approved users)",
    "private": "🔒 Private (accessible only to me)",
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


def _show_ingestion_result(response) -> None:
    """Display the result of a successful document ingestion."""
    if not response.ok:
        show_error(response)
        return

    try:
        result = response.json()
    except ValueError:
        st.error("The server returned an invalid ingestion response.")
        return

    if not isinstance(result, dict):
        st.error("The server returned an unexpected response.")
        return

    source = result.get("source") or "Unnamed source"
    chunks = result.get("chunks_created", 0)
    visibility = result.get("visibility", "private")

    st.success("Your source was successfully indexed.")

    st.markdown(f"**Source:** {source}")
    st.markdown(f"**Visibility:** `{visibility}`")
    st.markdown(f"**Chunks created:** {chunks}")

    if visibility == "shared":
        st.caption(
            "This shared document is now searchable by all approved users."
        )
    else:
        st.caption(
            "This private document is searchable only by your account."
        )


def _render_pdf_upload() -> None:
    """Upload and persist a PDF into the knowledge base."""
    st.markdown("#### Upload PDF")

    st.caption(
        "PDF documents are extracted, security-checked, split into "
        "chunks, embedded, and stored in Qdrant with the selected access scope."
    )

    with st.form("knowledge_pdf_form"):
        visibility = _select_visibility(key="knowledge_pdf_visibility")
        uploaded_file = st.file_uploader(
            "Choose a PDF document",
            type=["pdf"],
            accept_multiple_files=False,
        )

        submitted = st.form_submit_button(
            "📥 Upload and Index PDF",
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

    try:
        with st.spinner("Extracting, securing, and indexing your document..."):
            response = post(
                INGEST_PDF,
                files=files,
                data={"visibility": visibility},
                timeout=UPLOAD_TIMEOUT,
            )

        _show_ingestion_result(response)

    except Exception:
        st.exception(
            "An unexpected error occurred during PDF ingestion."
        )


def _render_text_upload() -> None:
    """Save plain text as a shared or private knowledge-base source."""
    st.markdown("#### Add Text")

    with st.form("knowledge_text_form"):
        visibility = _select_visibility(key="knowledge_text_visibility")
        source_name = st.text_input(
            "Source name (optional)",
            placeholder="Example: Company Research Guidelines",
        )

        text_content = st.text_area(
            "Document content",
            height=250,
            placeholder="Paste your notes, research, or document content...",
        )

        submitted = st.form_submit_button(
            "📥 Save and Index Text",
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

    try:
        with st.spinner("Security-checking and indexing your text..."):
            response = post(
                INGEST_CONTENT,
                json=payload,
                timeout=UPLOAD_TIMEOUT,
            )

        _show_ingestion_result(response)

    except Exception:
        st.exception(
            "An unexpected error occurred while indexing the text."
        )


def _render_url_import() -> None:
    """Fetch and save an external URL as a knowledge-base source."""
    st.markdown("#### Import from URL")

    st.caption(
        "The backend fetches and extracts the web page before "
        "performing security checks and indexing."
    )

    with st.form("knowledge_url_form"):
        visibility = _select_visibility(key="knowledge_url_visibility")
        url = st.text_input(
            "Article or document URL",
            placeholder="https://example.com/research-article",
        )

        submitted = st.form_submit_button(
            "🌐 Fetch and Index URL",
            use_container_width=True,
        )

    if not submitted:
        return

    if not url.strip():
        st.warning("Please provide a URL.")
        return

    try:
        with st.spinner("Fetching and indexing the web page..."):
            response = post(
                INGEST_CONTENT,
                json={
                    "url": url.strip(),
                    "visibility": visibility,
                },
                timeout=UPLOAD_TIMEOUT,
            )

        _show_ingestion_result(response)

    except Exception:
        st.exception(
            "An unexpected error occurred while importing the URL."
        )


def render() -> None:
    """Render the admin knowledge-base ingestion interface."""
    if not is_admin():
        st.warning("Only administrators can upload knowledge-base documents.")
        return

    st.markdown("#### 📚 Knowledge Base Management")

    st.caption(
        "Upload shared documents for all approved users, or private "
        "documents accessible only to your administrator account."
    )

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
