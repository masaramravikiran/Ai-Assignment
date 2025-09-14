"""
qa.py
Simple CLI Q&A that loads FAISS index and metadata, retrieves top-k chunks and calls LLM for answer.

Usage:
    python qa.py --index_dir ./faiss_index
"""
import argparse, os, pickle, textwrap
from typing import List
import numpy as np

def load_faiss(index_dir):
    import faiss
    idx = faiss.read_index(os.path.join(index_dir, "index.faiss"))
    with open(os.path.join(index_dir, "meta.pkl"), "rb") as f:
        meta = pickle.load(f)
    return idx, meta

def embed_text_openai(text, model="text-embedding-3-small"):
    import openai, os
    if not os.environ.get("OPENAI_API_KEY"):
        raise ValueError("Set OPENAI_API_KEY in env to use OpenAI embeddings.")
    res = openai.Embedding.create(input=text, model=model)
    return np.array(res["data"][0]["embedding"], dtype="float32")

def embed_text_local(text, model_name="all-MiniLM-L6-v2"):
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(model_name)
    return m.encode([text], convert_to_numpy=True)[0].astype("float32")

def retrieve(idx, meta, query_emb, top_k=5):
    D, I = idx.search(np.array([query_emb]), top_k)
    hits = []
    for score, i in zip(D[0], I[0]):
        if i < 0:
            continue
        item = meta[i].copy()
        item["_score"] = float(score)
        hits.append(item)
    return hits

def call_llm(context_text, question, use_openai=True, openai_model="gpt-4o-mini"):
    if use_openai:
        import openai, os
        if not os.environ.get("OPENAI_API_KEY"):
            raise ValueError("Set OPENAI_API_KEY in env to use OpenAI.")
        prompt = f\"\"\"You are a helpful assistant answering questions using the provided context. \
Be precise, concise, and if you use facts from the context, cite the page numbers in brackets like [page 12].

Context:
{context_text}

Question: {question}

Answer:\"\"\"
        res = openai.ChatCompletion.create(model=openai_model, messages=[{"role":"user","content":prompt}], max_tokens=512, temperature=0.0)
        return res["choices"][0]["message"]["content"].strip()
    else:
        # Fallback: a simple summarization using local model (not implemented: user can implement)
        return "Local LLM call not implemented. Please use OpenAI model or implement a local LLM call."

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--index_dir", default="./faiss_index")
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--embed_model", choices=["openai", "local"], default="openai")
    parser.add_argument("--llm", choices=["openai","local"], default="openai")
    args = parser.parse_args()

    idx, meta = load_faiss(args.index_dir)
    print("Index loaded. You can now ask questions (type 'exit' to quit).")
    while True:
        q = input("\nQuestion> ").strip()
        if not q:
            continue
        if q.lower() in ("exit","quit"):
            break
        # embed query
        if args.embed_model == "openai":
            q_emb = embed_text_openai(q)
        else:
            q_emb = embed_text_local(q)
        hits = retrieve(idx, meta, q_emb, top_k=args.top_k)
        context = "\\n\\n---\\n\\n".join([f\"(page {h['page']})\\n{h['text']}\" for h in hits])
        # Call LLM
        use_openai = (args.llm == "openai")
        answer = call_llm(context, q, use_openai=use_openai)
        print("\\n--- ANSWER ---\\n")
        print(answer)
        print("\\n--- SOURCES ---\\n")
        for h in hits:
            print(f\"- id={h['id']} page={h['page']} score={h.get('_score')}\")
        print("\\n")
if __name__ == '__main__':
    main()