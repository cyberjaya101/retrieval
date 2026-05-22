"""Generate rag_basics.pdf — short RAG primer for demos."""

from pathlib import Path

from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer
from reportlab.lib.units import inch

SECTIONS = [
    ("What is RAG?", False),
    (
        "Retrieval-Augmented Generation (RAG) grounds large language model answers in "
        "your own documents. Instead of relying on training data alone, the system "
        "retrieves relevant passages at query time and passes them to the model as context.",
        True,
    ),
    ("How This App Works", False),
    (
        "Step 1: Upload PDFs. Step 2: Text is split into chunks and embedded with "
        "sentence-transformers. Step 3: Vectors are stored in ChromaDB. Step 4: Your "
        "question retrieves the top matching chunks. Step 5: Ollama generates an answer "
        "with page-level citations.",
        True,
    ),
    ("Privacy and Cost", False),
    (
        "Everything runs locally — no API keys, no data leaving your machine. "
        "Ollama serves the LLM; ChromaDB stores embeddings on disk. Typical query "
        "latency is under one second after indexing.",
        True,
    ),
]


def main() -> None:
    out = Path(__file__).parent / "rag_basics.pdf"
    doc = SimpleDocTemplate(str(out), pagesize=letter)
    styles = getSampleStyleSheet()
    story = [Paragraph("RAG Document Q&A — Quick Primer", styles["Title"]), Spacer(1, 0.2 * inch)]
    for text, is_body in SECTIONS:
        style = styles["BodyText"] if is_body else styles["Heading2"]
        story.append(Paragraph(text, style))
        if is_body:
            story.append(Spacer(1, 0.08 * inch))
    doc.build(story)
    print(f"Created {out}")


if __name__ == "__main__":
    main()
