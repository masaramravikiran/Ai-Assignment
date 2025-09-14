"""
build_index.py
Builds embeddings for chunks and stores a FAISS index + metadata.

Usage:
    python build_index.py --chunks chunks.jsonl --index_dir ./faiss_index --model openai
"""
import argparse, os, json
from utils import load_jsonl, ensure_dir
import numpy as np

def build_with_openai(chunks, openai_client, embedding_model="text-embedding-3-small"):
    # openai_client is the openai module
    embeddings = []
    for c in chunks:
        txt = c["text"]
        res = openai_client.Embedding.create(input=txt, model=embedding_model)
        emb = res["data"][0]["embedding"]
        embeddings.append(emb)
    return np.array(embeddings, dtype="float32")

def build_with_local_model(chunks, model_name="all-MiniLM-L6-v2"):
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(model_name)
    texts = [c["text"] for c in chunks]
    embs = model.encode(texts, show_progress_bar=True, convert_to_numpy=True)
    return embs.astype("float32")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunks", required=True, help="Input chunks jsonl")
    parser.add_argument("--index_dir", default="./faiss_index", help="Output directory")
    parser.add_argument("--model", choices=["openai", "local"], default="openai")
    parser.add_argument("--openai_model", default="text-embedding-3-small")
    parser.add_argument("--local_model", default="all-MiniLM-L6-v2")
    args = parser.parse_args()

    chunks = load_jsonl(args.chunks)
    ensure_dir(args.index_dir)

    if args.model == "openai":
        import openai
        if not os.environ.get("OPENAI_API_KEY"):
            raise ValueError("Set OPENAI_API_KEY in env to use OpenAI embeddings.")
        print("Building embeddings with OpenAI...")
        embs = build_with_openai(chunks, openai, embedding_model=args.openai_model)
    else:
        print("Building embeddings with local sentence-transformers...")
        embs = build_with_local_model(chunks, model_name=args.local_model)

    # Save embeddings and metadata to FAISS
    import faiss
    dim = embs.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embs)
    faiss.write_index(index, os.path.join(args.index_dir, "index.faiss"))

    # Save metadata
    import pickle
    with open(os.path.join(args.index_dir, "meta.pkl"), "wb") as f:
        pickle.dump(chunks, f)

    print(f"Stored FAISS index with {embs.shape[0]} vectors at {args.index_dir}")

if __name__ == "__main__":
    main()