"""Unit tests for rag_pipeline.py (no Ollama required)."""

from langchain_core.documents import Document

from rag_pipeline import split_documents


def _make_pages(n: int) -> list[Document]:
    return [
        Document(
            page_content=f"Paragraph about topic {i}. " * 30,
            metadata={"source": "test.pdf", "page": i},
        )
        for i in range(n)
    ]


class TestSplitDocuments:
    def test_splits_long_documents(self):
        pages = _make_pages(3)
        chunks = split_documents(pages)
        assert len(chunks) > len(pages)

    def test_preserves_metadata(self):
        pages = [Document(page_content="Short text.", metadata={"source": "a.pdf", "page": 0})]
        chunks = split_documents(pages)
        assert chunks[0].metadata.get("source") == "a.pdf"

    def test_chunk_size_reasonable(self):
        pages = _make_pages(1)
        chunks = split_documents(pages)
        for c in chunks:
            assert len(c.page_content) <= 600
