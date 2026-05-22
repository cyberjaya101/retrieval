"""
Utility helpers for the RAG Document Q&A app.
"""

import tempfile
from pathlib import Path
from typing import List

from langchain_core.documents import Document

from config import EXAMPLES_DIR


def save_uploaded_files(uploaded_files) -> List[str]:
    """
    Persist Streamlit UploadedFile objects to a temp directory.

    Returns a list of absolute paths to the saved files.
    """
    saved_paths: List[str] = []
    tmp_dir = tempfile.mkdtemp()

    for uploaded_file in uploaded_files:
        dest = Path(tmp_dir) / uploaded_file.name
        dest.write_bytes(uploaded_file.getbuffer())
        saved_paths.append(str(dest))

    return saved_paths


def format_source_citations(source_docs: List[Document]) -> str:
    """
    Convert retrieved Document chunks into a readable citation block.
    Groups chunks by source filename and page number.
    """
    if not source_docs:
        return "_No source documents retrieved._"

    seen: set = set()
    lines: List[str] = ["**Sources:**"]

    for doc in source_docs:
        meta = doc.metadata
        source = Path(meta.get("source", "Unknown")).name
        page = meta.get("page", 0) + 1  # 0-indexed → 1-indexed
        key = (source, page)

        if key not in seen:
            seen.add(key)
            snippet = doc.page_content[:120].replace("\n", " ").strip()
            lines.append(f"- **{source}**, p. {page} — _{snippet}…_")

    return "\n".join(lines)


def get_document_stats(source_docs: List[Document]) -> dict:
    """Return basic stats about retrieved chunks for debugging / display."""
    if not source_docs:
        return {"chunks": 0, "unique_sources": 0}

    sources = {Path(d.metadata.get("source", "?")).name for d in source_docs}
    return {
        "chunks": len(source_docs),
        "unique_sources": len(sources),
        "source_names": sorted(sources),
    }


def get_example_pdf_paths() -> List[str]:
    """Return absolute paths to bundled sample PDFs in examples/."""
    if not EXAMPLES_DIR.exists():
        return []
    return sorted(str(p) for p in EXAMPLES_DIR.glob("*.pdf"))


def validate_pdf_files(uploaded_files) -> List[str]:
    """
    Validate that all uploaded files are PDFs.
    Returns a list of error messages (empty if all are valid).
    """
    errors: List[str] = []
    for f in uploaded_files:
        if not f.name.lower().endswith(".pdf"):
            errors.append(f"'{f.name}' is not a PDF file.")
        if f.size == 0:
            errors.append(f"'{f.name}' is empty.")
        if f.size > 50 * 1024 * 1024:  # 50 MB guard
            errors.append(f"'{f.name}' exceeds the 50 MB limit.")
    return errors


def apply_custom_css() -> None:
    """Inject minimal CSS to polish the Streamlit UI."""
    st.markdown(
        """
        <style>
        /* Sidebar header */
        section[data-testid="stSidebar"] h1 {
            font-size: 1.3rem;
        }
        /* Answer box */
        .answer-box {
            background: #f0f4ff;
            border-left: 4px solid #4a6cf7;
            border-radius: 6px;
            padding: 1rem 1.2rem;
            margin-top: 0.5rem;
        }
        /* Source citation block */
        .source-box {
            background: #fafafa;
            border: 1px solid #e0e0e0;
            border-radius: 6px;
            padding: 0.8rem 1rem;
            font-size: 0.85rem;
            margin-top: 0.5rem;
        }
        /* Metric cards */
        div[data-testid="metric-container"] {
            background: #f7f9fc;
            border-radius: 8px;
            padding: 0.5rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
