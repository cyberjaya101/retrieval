# Sample Documents

Bundled PDFs for trying DocMind without uploading your own files.

| File | Description |
|------|-------------|
| `sample_ai_ml.pdf` | AI/ML reference guide — RAG, transformers, vector DBs |
| `rag_basics.pdf` | Short primer on how this app works |

**In the app:** sidebar → **Load sample documents**

**Regenerate:**

```bash
python documents/create_sample_pdf.py   # also updates documents/sample_ai_ml.pdf
cp documents/sample_ai_ml.pdf examples/
python examples/create_rag_basics.py
```
