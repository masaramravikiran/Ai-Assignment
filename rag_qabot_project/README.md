# RAG Q&A Bot — Project Template

This project implements a Retrieval-Augmented Generation (RAG) Q&A bot for a large PDF manual (500 pages).
It includes scripts to ingest the PDF, chunk the text, build a FAISS vector index, and run a simple query interface.

## What’s included
- `ingest.py` — extract text from PDF and chunk it smartly (overlapping semantic chunks).
- `build_index.py` — create embeddings (OpenAI or sentence-transformers) and store them in FAISS.
- `qa.py` — load the FAISS index and answer user queries by retrieving relevant chunks and calling an LLM.
- `app.py` — convenience CLI / Streamlit launcher.
- `utils.py` — helper functions.
- `requirements.txt` — Python dependencies.
- `example.env` — example environment variables to set (like `OPENAI_API_KEY`).
- `AI Engineer - Assignment.pdf` — the provided assignment document.

## Quick start (recommended)
1. Create a Python venv and activate it:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. Set environment variables (example):
   ```bash
   cp example.env .env
   # Edit .env to add your OPENAI_API_KEY (if using OpenAI)
   export OPENAI_API_KEY="sk-..."
   ```

3. Ingest and build the index:
   ```bash
   python ingest.py --pdf "AI Engineer - Assignment.pdf" --out chunks.jsonl
   python build_index.py --chunks chunks.jsonl --index_dir ./faiss_index --model openai
   ```

   *If you prefer local embeddings (no OpenAI), set `--model local` for sentence-transformers.*

4. Run the CLI QA bot:
   ```bash
   python qa.py --index_dir ./faiss_index
   ```

## Notes and design choices

- **Chunking strategy**: `ingest.py` applies a hybrid approach — split on paragraphs, then create overlapping windowed chunks with a target token size, preserving section headings when available. Overlap helps retrieval accuracy.
- **Embeddings**: Supports OpenAI embeddings (fast, high-quality) or local `sentence-transformers` models (`all-MiniLM-L6-v2`) when offline.
- **Vector store**: FAISS (flat index) for speed and local persistence. Metadata per chunk is stored alongside (source page, chunk_id).
- **Retrieval**: k-nearest neighbors with simple score thresholding. The `qa.py` concatenates top-k chunks as context prompt and calls the LLM for an answer.
- **Prompting**: Conservative system prompt asking the LLM to cite which chunk/page the information came from.

## Limitations & next steps
- This is a demo-grade pipeline focusing on clarity and reproducibility. For production, consider:
  - Using hybrid search (BM25 + dense) or deeper reranking.
  - Storing embeddings and metadata in a managed vector DB (Pinecone, Weaviate) for scale.
  - Adding tests, CI, and a small web UI.

## License
MIT