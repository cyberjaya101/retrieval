"""Unit tests for utils.py helpers."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from langchain_core.documents import Document

from utils import (
    format_source_citations,
    get_document_stats,
    get_example_pdf_paths,
    validate_pdf_files,
)


def _mock_upload(name: str, size: int = 1024) -> MagicMock:
    f = MagicMock()
    f.name = name
    f.size = size
    return f


class TestValidatePdfFiles:
    def test_valid_pdf(self):
        assert validate_pdf_files([_mock_upload("report.pdf")]) == []

    def test_rejects_non_pdf(self):
        errors = validate_pdf_files([_mock_upload("notes.txt")])
        assert len(errors) == 1
        assert "not a PDF" in errors[0]

    def test_rejects_empty_file(self):
        errors = validate_pdf_files([_mock_upload("empty.pdf", size=0)])
        assert any("empty" in e for e in errors)

    def test_rejects_oversized_file(self):
        huge = 51 * 1024 * 1024
        errors = validate_pdf_files([_mock_upload("big.pdf", size=huge)])
        assert any("50 MB" in e for e in errors)


class TestFormatSourceCitations:
    def test_empty_returns_placeholder(self):
        assert "No source" in format_source_citations([])

    def test_deduplicates_same_page(self):
        docs = [
            Document(page_content="chunk one", metadata={"source": "/a/report.pdf", "page": 2}),
            Document(page_content="chunk two", metadata={"source": "/a/report.pdf", "page": 2}),
        ]
        out = format_source_citations(docs)
        assert out.count("report.pdf") == 1
        assert "p. 3" in out


class TestGetDocumentStats:
    def test_empty(self):
        assert get_document_stats([]) == {"chunks": 0, "unique_sources": 0}

    def test_counts_sources(self):
        docs = [
            Document(page_content="a", metadata={"source": "/x/a.pdf", "page": 0}),
            Document(page_content="b", metadata={"source": "/x/b.pdf", "page": 1}),
        ]
        stats = get_document_stats(docs)
        assert stats["chunks"] == 2
        assert stats["unique_sources"] == 2


class TestExamplePaths:
    def test_examples_dir_has_pdfs(self):
        paths = get_example_pdf_paths()
        assert len(paths) >= 1
        assert all(Path(p).suffix == ".pdf" for p in paths)
