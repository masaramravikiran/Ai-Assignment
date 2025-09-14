"""
ingest.py
Extracts text from a PDF, applies chunking, and writes a JSONL file of chunks with metadata.

Usage:
    python ingest.py --pdf "AI Engineer - Assignment.pdf" --out chunks.jsonl
"""
import argparse, json, os
from PyPDF2 import PdfReader
from utils import chunk_text, save_jsonl

def extract_text_from_pdf(pdf_path):
    reader = PdfReader(pdf_path)
    pages = []
    for i, page in enumerate(reader.pages):
        try:
            text = page.extract_text() or ""
        except Exception:
            text = ""
        pages.append({"page": i+1, "text": text})
    return pages

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", required=True, help="PDF file path")
    parser.add_argument("--out", default="chunks.jsonl", help="Output jsonl file")
    parser.add_argument("--max_chars", type=int, default=2000)
    parser.add_argument("--overlap", type=int, default=200)
    args = parser.parse_args()

    pages = extract_text_from_pdf(args.pdf)
    chunks = []
    chunk_id = 0
    for p in pages:
        text = p["text"] or ""
        page_num = p["page"]
        # Split text into chunks
        parts = chunk_text(text, max_chars=args.max_chars, overlap=args.overlap)
        for i, part in enumerate(parts):
            chunk_id += 1
            chunks.append({
                "id": f"chunk_{chunk_id}",
                "page": page_num,
                "text": part
            })
    save_jsonl(args.out, chunks)
    print(f"Wrote {len(chunks)} chunks to {args.out}")

if __name__ == "__main__":
    main()