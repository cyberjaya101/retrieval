"""
Run this script once to generate sample_ai_ml.pdf in the documents/ folder.

    python documents/create_sample_pdf.py
"""

from pathlib import Path

try:
    from reportlab.lib.pagesizes import letter
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import inch
    REPORTLAB = True
except ImportError:
    REPORTLAB = False


CONTENT = [
    ("Introduction to Artificial Intelligence", False),
    (
        "Artificial Intelligence (AI) is the simulation of human intelligence processes by "
        "machines, especially computer systems. AI encompasses machine learning, natural language "
        "processing, computer vision, robotics, and expert systems. The field was formally founded "
        "at the Dartmouth Conference in 1956 by John McCarthy, Marvin Minsky, Nathaniel Rochester, "
        "and Claude Shannon.",
        True,
    ),
    ("Machine Learning Fundamentals", False),
    (
        "Machine Learning (ML) is a subset of AI that enables systems to learn and improve from "
        "experience without being explicitly programmed. Key categories include: "
        "(1) Supervised Learning — the model trains on labeled data to predict outputs for new inputs. "
        "Examples: linear regression, decision trees, support vector machines, neural networks. "
        "(2) Unsupervised Learning — the model finds hidden patterns in unlabeled data. "
        "Examples: k-means clustering, PCA, autoencoders. "
        "(3) Reinforcement Learning — an agent learns by interacting with an environment and "
        "receiving reward signals. Used in game-playing AI (AlphaGo) and robotics.",
        True,
    ),
    ("Deep Learning and Neural Networks", False),
    (
        "Deep Learning uses multi-layered artificial neural networks (ANNs) inspired by the human "
        "brain. Key architectures: "
        "Convolutional Neural Networks (CNNs) excel at image recognition and computer vision. "
        "Recurrent Neural Networks (RNNs) and LSTMs handle sequential data like text and time series. "
        "Transformers, introduced in 'Attention Is All You Need' (Vaswani et al., 2017), power modern "
        "large language models such as GPT-4, Claude, and Gemini. "
        "Deep learning requires large datasets and significant compute but achieves state-of-the-art "
        "performance across vision, language, and audio tasks.",
        True,
    ),
    ("Natural Language Processing", False),
    (
        "Natural Language Processing (NLP) bridges human language and machine understanding. "
        "Core tasks include: tokenization, part-of-speech tagging, named entity recognition (NER), "
        "sentiment analysis, machine translation, text summarization, and question answering. "
        "Modern NLP is dominated by pre-trained transformer models fine-tuned on downstream tasks. "
        "BERT (Bidirectional Encoder Representations from Transformers) by Google achieved "
        "breakthrough performance on the GLUE benchmark in 2018. "
        "Retrieval-Augmented Generation (RAG) combines document retrieval with generative models "
        "to produce factually grounded answers — a technique widely used in enterprise AI systems.",
        True,
    ),
    ("Retrieval-Augmented Generation (RAG)", False),
    (
        "RAG is an AI framework that enhances large language model (LLM) outputs by retrieving "
        "relevant information from an external knowledge base before generating a response. "
        "The pipeline has three stages: "
        "(1) Indexing — documents are split into chunks, embedded into dense vectors, and stored in "
        "a vector database such as ChromaDB, Pinecone, or Weaviate. "
        "(2) Retrieval — at query time, the question is embedded and the top-k most similar chunks "
        "are retrieved using cosine or dot-product similarity. "
        "(3) Generation — the retrieved chunks are passed as context to the LLM, which generates an "
        "answer grounded in the source documents. "
        "RAG reduces hallucination, enables up-to-date knowledge, and allows domain-specific Q&A "
        "without expensive full fine-tuning.",
        True,
    ),
    ("Vector Databases and Embeddings", False),
    (
        "An embedding is a dense, fixed-size numerical representation of text, images, or other "
        "data that captures semantic meaning. Similar items cluster near each other in vector space. "
        "The sentence-transformers library provides lightweight, high-quality text embeddings; "
        "the all-MiniLM-L6-v2 model produces 384-dimensional vectors and runs entirely on CPU. "
        "Vector databases (ChromaDB, Pinecone, Qdrant, Milvus) are optimised for approximate "
        "nearest-neighbour (ANN) search at scale, supporting millions of vectors with sub-second "
        "query latency.",
        True,
    ),
    ("LLM Evaluation and Responsible AI", False),
    (
        "Evaluating LLMs requires both automatic metrics (BLEU, ROUGE, BERTScore, perplexity) and "
        "human evaluation for fluency, factuality, and harmlessness. "
        "Key safety concerns: hallucination (confident but false outputs), bias amplification, "
        "prompt injection attacks, and data privacy leakage. "
        "Responsible AI practices include RLHF (Reinforcement Learning from Human Feedback), "
        "Constitutional AI, red-teaming, model cards, and watermarking generated content. "
        "Frameworks like LangChain, LlamaIndex, and Haystack simplify building production RAG "
        "systems with observability, caching, and evaluation built in.",
        True,
    ),
]


def generate_with_reportlab(output_path: Path) -> None:
    doc = SimpleDocTemplate(str(output_path), pagesize=letter)
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "Title2", parent=styles["Heading1"], fontSize=16, spaceAfter=12
    )
    heading_style = ParagraphStyle(
        "Heading2", parent=styles["Heading2"], fontSize=13, spaceBefore=16, spaceAfter=6
    )
    body_style = styles["BodyText"]
    body_style.leading = 14

    story = []
    story.append(Paragraph("AI & Machine Learning — Reference Guide", title_style))
    story.append(Spacer(1, 0.2 * inch))

    for text, is_body in CONTENT:
        style = body_style if is_body else heading_style
        story.append(Paragraph(text, style))
        if is_body:
            story.append(Spacer(1, 0.1 * inch))

    doc.build(story)
    print(f"Created: {output_path}")


def generate_fallback_txt(output_path: Path) -> None:
    """Write a plain-text file as a last resort (not a real PDF)."""
    txt_path = output_path.with_suffix(".txt")
    lines = []
    for text, _ in CONTENT:
        lines.append(text)
        lines.append("")
    txt_path.write_text("\n".join(lines))
    print(
        f"reportlab not available — wrote plain text to {txt_path}\n"
        "Install reportlab for a proper PDF:  pip install reportlab"
    )


if __name__ == "__main__":
    out = Path(__file__).parent / "sample_ai_ml.pdf"
    if REPORTLAB:
        generate_with_reportlab(out)
    else:
        generate_fallback_txt(out)
