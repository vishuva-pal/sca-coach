import re
import hashlib
from typing import List

def file_sha1_bytes(b: bytes) -> str:
    h = hashlib.sha1()
    h.update(b)
    return h.hexdigest()

def file_sha1(path: str) -> str:
    with open(path, "rb") as f:
        return file_sha1_bytes(f.read())

def chunk_text(text: str, size: int = 1200, overlap: int = 200) -> List[str]:
    text = re.sub(r"\s+", " ", text or "").strip()
    if not text:
        return []
    i, chunks = 0, []
    while i < len(text):
        end = min(len(text), i + size)
        chunks.append(text[i:end])
        i = max(0, end - overlap)
        if end == len(text):
            break
    return chunks
