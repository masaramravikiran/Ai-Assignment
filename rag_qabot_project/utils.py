import os, json, math
from typing import List, Dict

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

def save_jsonl(path: str, items: List[Dict]):
    with open(path, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")

def load_jsonl(path: str):
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            items.append(json.loads(line))
    return items

def chunk_text(text: str, max_chars: int = 2000, overlap: int = 200):
    """
    Simple character-based chunker with overlap. Prefer paragraph boundaries where possible.
    Returns list of chunks.
    """
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks = []
    current = ""
    for p in paragraphs:
        if len(current) + len(p) + 2 <= max_chars:
            current = (current + "\n\n" + p).strip()
        else:
            if current:
                chunks.append(current)
            # if paragraph itself is bigger than max_chars, do a hard split
            if len(p) > max_chars:
                # split p into hard segments
                for i in range(0, len(p), max_chars - overlap):
                    chunks.append(p[i:i + max_chars])
                current = ""
            else:
                current = p
    if current:
        chunks.append(current)
    # add overlap
    if overlap and len(chunks) > 1:
        overlapped = []
        for i, c in enumerate(chunks):
            if i == 0:
                overlapped.append(c)
            else:
                prev = overlapped[-1]
                # take last `overlap` chars from prev and prepend
                prefix = prev[-overlap:]
                overlapped.append(prefix + "\n\n" + c)
        chunks = overlapped
    return chunks