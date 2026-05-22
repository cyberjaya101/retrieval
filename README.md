# 🤖 retrieval

> Local-first RAG with Ollama and ChromaDB. Upload PDFs, get answers with citations. Zero API costs.

## Why This Exists

ChatGPT hallucinates. RAG grounds every response in your documents and cites page numbers.

## Features

- **Source Citations** - Every answer includes page numbers
- **Sub-Second Queries** - Optimized semantic search
- **100% Local** - Ollama + ChromaDB, no cloud
- **Zero API Costs** - No OpenAI bills

## Quick Start

```bash
brew install ollama
ollama pull llama3.2
pip install -r requirements.txt
streamlit run app.py
```

## Example

```
Q: "What is RAG?"
A: RAG combines retrieval with generation to ground LLM 
   responses, reducing hallucination by up to 90%.
   [Source: sample_ai_ml.pdf, p.3]
```

## Tech Stack

LangChain • ChromaDB • Ollama • Streamlit • HuggingFace

## License

MIT
