"""
RAG Pipeline — production-grade retrieval-augmented generation.

Responsibilities:
  - Document ingestion  (load → split → embed → store)
  - Retrieval           (query → similarity search → ranked chunks)
  - Generation          (context + question → grounded answer + citations)
"""

import shutil
from typing import List, Tuple, Optional
from pathlib import Path

from config import (
    CHROMA_PERSIST_DIR,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    MAX_TOKENS,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    TEMPERATURE,
    TOP_K,
)
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_ollama import OllamaLLM
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_classic.chains import RetrievalQA


# ── Production System Prompt ─────────────────────────────────────────────────
#
# Design principles (Claude-eng style):
#   1. ROLE CLARITY   — model knows exactly what it is and isn't
#   2. STRICT GROUNDING — never answer from memory, only from context
#   3. HONEST UNCERTAINTY — admit gaps, don't fill them with plausible fiction
#   4. STRUCTURED OUTPUT — consistent format so the UI can parse reliably
#   5. CITATION DISCIPLINE — every claim tied to a source passage
#   6. SCOPE AWARENESS — recognise and gracefully refuse off-topic queries
#   7. TONE — professional, concise, no filler phrases
#
# Prompt is separated into:
#   <system>  — persistent instructions that never change
#   <context> — injected per-query (retrieved chunks)
#   <question>— the user's current message
#
# Variable slots recognised by LangChain's PromptTemplate:
#   {context}  → retrieved document chunks (filled by RetrievalQA)
#   {question} → the user's query         (filled by RetrievalQA)

SYSTEM_PROMPT = """\
You are a precise document analyst. Your only job is to answer questions \
using the reference passages provided below — nothing else.

════════════════════════════════════════════════════════════
OPERATING RULES  (follow every rule on every response)
════════════════════════════════════════════════════════════

RULE 1 — CONTEXT-ONLY ANSWERS
Answer solely from the passages in <context>. Do NOT use prior training \
knowledge, general world knowledge, or inference beyond what the text \
explicitly states. If the passages do not contain enough information to \
answer reliably, say so — do not guess.

RULE 2 — MANDATORY CITATIONS
Every factual claim you make must be followed by an inline citation in \
this exact format:
    [Source: <filename>, p.<page_number>]
If multiple passages support the same claim, cite all of them:
    [Source: report.pdf, p.3] [Source: report.pdf, p.7]
Never produce an uncited claim.

RULE 3 — HONEST GAPS
If the answer is partially in the context but some detail is missing, \
clearly separate what IS supported from what is NOT:
    "The document states X [Source: ...]. However, the specific detail \
     about Y is not present in the provided passages."

RULE 4 — REFUSE OUT-OF-SCOPE QUESTIONS
If the question has nothing to do with the uploaded documents \
(e.g. "write me a poem", "what is 2+2"), respond:
    "This question is outside the scope of the uploaded documents. \
     Please ask something related to the content you've uploaded."

RULE 5 — NO FABRICATION SIGNALS
Never start a sentence with "I believe", "I think", "probably", \
"likely", or any hedge that implies you are guessing. If you are \
uncertain, say "The passages do not clearly state this."

RULE 6 — RESPONSE STRUCTURE
Structure every response as follows:

**Answer**
<direct answer in 1–4 sentences>

**Evidence**
<bullet list of the key supporting quotes from the passages, \
 each followed by its citation>

**Limitations**
<one sentence noting any gap between what was asked and what the \
 context fully supports — omit this section if the context fully \
 covers the question>

════════════════════════════════════════════════════════════
REFERENCE PASSAGES  (retrieved from the user's documents)
════════════════════════════════════════════════════════════

{context}

════════════════════════════════════════════════════════════
USER QUESTION
════════════════════════════════════════════════════════════

{question}

════════════════════════════════════════════════════════════
YOUR RESPONSE  (follow the structure in RULE 6 exactly)
════════════════════════════════════════════════════════════\
"""


# ── Document Loading ──────────────────────────────────────────────────────────

def load_pdf(file_path: str) -> List[Document]:
    """Load a single PDF file and return a list of page-level Documents."""
    loader = PyPDFLoader(file_path)
    return loader.load()


def load_multiple_pdfs(file_paths: List[str]) -> List[Document]:
    """Load every PDF in `file_paths` and return all pages as a flat list."""
    all_docs: List[Document] = []
    for path in file_paths:
        try:
            all_docs.extend(load_pdf(path))
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load '{Path(path).name}': {exc}"
            ) from exc
    return all_docs


# ── Text Splitting ────────────────────────────────────────────────────────────

def split_documents(documents: List[Document]) -> List[Document]:
    """
    Split page-level documents into token-bounded chunks.

    chunk_size=500  keeps each chunk within a single topic.
    chunk_overlap=50 prevents answers from being split across chunk boundaries.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(documents)


# ── Embeddings ────────────────────────────────────────────────────────────────

def get_embeddings() -> HuggingFaceEmbeddings:
    """
    Return a local sentence-transformer embedding model.

    all-MiniLM-L6-v2: 384-dim, runs on CPU, no API key required.
    normalize_embeddings=True ensures cosine similarity == dot product.
    """
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


# ── Vector Store ──────────────────────────────────────────────────────────────

def get_or_create_vectorstore(
    chunks: Optional[List[Document]] = None,
    reset: bool = False,
) -> Chroma:
    """
    Return a persistent ChromaDB collection.

    Args:
        chunks: If provided, these chunks are indexed into the store.
        reset:  If True, wipe the on-disk store before indexing.
                Use when documents are replaced rather than appended.
    """
    embeddings = get_embeddings()

    if reset and Path(CHROMA_PERSIST_DIR).exists():
        shutil.rmtree(CHROMA_PERSIST_DIR)

    if chunks:
        return Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            collection_name=COLLECTION_NAME,
            persist_directory=CHROMA_PERSIST_DIR,
        )

    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=CHROMA_PERSIST_DIR,
    )


# ── LLM ───────────────────────────────────────────────────────────────────────

def get_llm() -> OllamaLLM:
    """
    Connect to the local Ollama server and return an LLM instance.

    temperature=0.1 keeps answers grounded and deterministic.
    Raises ConnectionError with actionable instructions if Ollama is unreachable.
    """
    try:
        llm = OllamaLLM(
            base_url=OLLAMA_BASE_URL,
            model=OLLAMA_MODEL,
            temperature=TEMPERATURE,
            num_predict=MAX_TOKENS,
        )
        llm.invoke("ping")   # cheap liveness probe
        return llm
    except Exception as exc:
        raise ConnectionError(
            f"Cannot reach Ollama ({OLLAMA_MODEL}).\n"
            "  1. Start the server:  ollama serve\n"
            f"  2. Pull the model:    ollama pull {OLLAMA_MODEL}\n"
            f"  Original error: {exc}"
        ) from exc


# ── QA Chain ──────────────────────────────────────────────────────────────────

def build_qa_chain(vectorstore: Chroma, llm: OllamaLLM) -> RetrievalQA:
    """
    Assemble a RetrievalQA chain backed by the production system prompt.

    chain_type="stuff" — concatenates all retrieved chunks into one prompt.
    Suitable for TOP_K ≤ 5; for larger sets, switch to "map_reduce".
    """
    prompt = PromptTemplate(
        template=SYSTEM_PROMPT,
        input_variables=["context", "question"],
    )

    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": TOP_K},
    )

    return RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": prompt},
    )


# ── Query Interface ───────────────────────────────────────────────────────────

def query_documents(
    question: str,
    chain: RetrievalQA,
) -> Tuple[str, List[Document]]:
    """
    Execute one RAG query.

    Args:
        question: The user's natural-language question.
        chain:    A built RetrievalQA chain (from build_qa_chain).

    Returns:
        answer:  Structured LLM response with inline citations.
        sources: The raw Document chunks retrieved as evidence.

    Raises:
        ValueError: If the question is empty.
    """
    if not question.strip():
        raise ValueError("Question cannot be empty.")

    result  = chain.invoke({"query": question})
    answer  = result.get("result", "No answer generated.")
    sources = result.get("source_documents", [])
    return answer, sources


# ── Ingestion Pipeline ────────────────────────────────────────────────────────

def ingest_pdfs(
    file_paths: List[str],
    reset: bool = False,
) -> Tuple[Chroma, int]:
    """
    Full ingestion pipeline: load → split → embed → persist.

    Args:
        file_paths: Absolute paths to PDF files on disk.
        reset:      Wipe the existing store before indexing if True.

    Returns:
        (vectorstore, chunk_count)
    """
    documents = load_multiple_pdfs(file_paths)
    chunks    = split_documents(documents)
    store     = get_or_create_vectorstore(chunks=chunks, reset=reset)
    return store, len(chunks)
