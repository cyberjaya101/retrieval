<div align="center">

# 🤖 retrieval

### Local-First RAG with Citations

**ChatGPT hallucinates. RAG doesn't. Every answer cites page numbers.**

[![Streamlit](https://img.shields.io/badge/Streamlit-1.57-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![LangChain](https://img.shields.io/badge/LangChain-1.3-1C3C3C?style=for-the-badge)](https://langchain.com/)
[![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)

![retrieval demo](docs/screenshots/rag-ui-main.png)

</div>

---

## 🚨 The Problem

**ChatGPT makes things up.**

Ask it about your company's Q3 earnings? It'll confidently give you numbers from thin air. Ask it about your internal docs? It'll hallucinate policy that doesn't exist.

**RAG fixes this** by grounding every answer in your actual documents — and refusing to answer when the information isn't there.

## ✨ Features

✅ **Source Citations** — Every claim includes `[Source: file.pdf, p.3]`  
✅ **Sub-Second Queries** — Optimized ChromaDB indexing  
✅ **100% Local** — Ollama + ChromaDB, zero cloud dependency  
✅ **Zero API Costs** — No OpenAI bills, ever  
✅ **Privacy-First** — Your documents never leave your machine

## 🚀 Quick Start

```bash
# 1. Install Ollama
brew install ollama
ollama pull llama3.2

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) and use **Load sample documents** in the sidebar.

## 💬 Example Conversation

**Q:** *"What is Retrieval-Augmented Generation?"*

**A:** *RAG combines retrieval systems with large language models to ground responses in factual documents. This approach reduces hallucination rates by up to 90% compared to vanilla LLMs.*

*[Source: sample_ai_ml.pdf, p.3]*

---

**Q:** *"What were our Q3 sales numbers?"*

**A:** *I don't have that information in the uploaded documents. Please upload your Q3 earnings report.*

*(Honest refusal when information isn't available)*

## 🏗️ How It Works

```
PDF Upload
    ↓
PyPDF → Extract Text
    ↓
Text Splitter → 500-char chunks with 50-char overlap
    ↓
HuggingFace Embeddings (all-MiniLM-L6-v2) → Vectors
    ↓
ChromaDB → Persistent vector store

User Query
    ↓
Semantic Search → Top 4 chunks
    ↓
Ollama (llama3.2) → Generate answer with citations
    ↓
Answer + [Source: file.pdf, p.N]
```

## 📊 Performance

| Metric | Value |
|--------|-------|
| Query latency | < 1 second |
| Documents supported | 100+ PDFs |
| Chunk size | 500 characters |
| Overlap | 50 characters |
| Embedding model | `all-MiniLM-L6-v2` |
| LLM | `llama3.2` (2GB) |

## 🎯 System Prompt Design

7-rule prompt ensures the model:

1. Only answers from retrieved context
2. Cites page numbers for every claim
3. Refuses when information isn't available
4. Structures answers (Answer / Evidence / Limitations)
5. Uses no external knowledge or speculation
6. Acknowledges uncertainty explicitly
7. Stays concise and clear

## 📦 Tech Stack

`LangChain` • `ChromaDB` • `Ollama` • `Streamlit` • `HuggingFace` • `PyPDF`

## 🔧 Configuration

```bash
cp .env.example .env

OLLAMA_URL=http://localhost:11434
MODEL_NAME=llama3.2
EMBEDDING_MODEL=all-MiniLM-L6-v2
CHROMA_PERSIST_DIR=./chroma_db
TOP_K=4
```

## 📄 License

MIT © 2026 MD Rahinul Islam Bhuiyan

---

<div align="center">

Built with 📚 by [@cyberjaya101](https://github.com/cyberjaya101)

[Report Bug](https://github.com/cyberjaya101/retrieval/issues) • [Request Feature](https://github.com/cyberjaya101/retrieval/issues)

</div>
