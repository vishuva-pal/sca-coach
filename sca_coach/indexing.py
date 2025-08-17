from __future__ import annotations
import os
from typing import Dict, Any, List

import streamlit as st
import chromadb
from chromadb.utils import embedding_functions
from pypdf import PdfReader

from .config import CHROMA_DIR, PAPERS_DIR, COLLECTION_NAME, EMBED_MODEL_NAME
from .utils import file_sha1, chunk_text


class PaperIndex:
    """
    Handles persistent Chroma vector store, PDF ingestion, and semantic search.
    """

    def __init__(self):
        # Initialize Chroma persistent client
        try:
            self.client = chromadb.PersistentClient(path=CHROMA_DIR)
        except Exception as e:
            st.error(f"Chroma initialization failed: {e}")
            st.stop()

        # Embedding function (SentenceTransformers)
        self.embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=EMBED_MODEL_NAME
        )

        # Create or load collection
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=self.embed_fn,
            metadata={"hnsw:space": "cosine"},
        )

    def ingest_pdf(self, path: str) -> int:
        """
        Parse a single PDF, chunk its text, and upsert into Chroma.
        Returns: number of chunks added.
        """
        reader = PdfReader(path)
        title = (
            reader.metadata.title
            if reader.metadata and getattr(reader.metadata, "title", None)
            else os.path.basename(path)
        )
        sha = file_sha1(path)
        added = 0

        for page_num, page in enumerate(reader.pages, start=1):
            try:
                text = page.extract_text() or ""
            except Exception:
                text = ""
            if not text.strip():
                continue

            for idx, chunk in enumerate(chunk_text(text)):
                uid = f"{sha}-{page_num}-{idx}"
                meta = {
                    "source": os.path.basename(path),
                    "page": page_num,
                    "title": title,
                    "paper_id": sha,
                }
                # upsert ensures idempotency across re-ingests
                self.collection.upsert(ids=[uid], metadatas=[meta], documents=[chunk])
                added += 1

        return added

    def ingest_folder(self, folder: str = PAPERS_DIR) -> Dict[str, Any]:
        """
        Legacy ingest (simple map of filename -> chunk count).
        Kept for compatibility; prefer ingest_with_progress for richer output.
        """
        os.makedirs(folder, exist_ok=True)
        files = [
            os.path.join(folder, f) for f in os.listdir(folder) if f.lower().endswith(".pdf")
        ]
        results: Dict[str, Any] = {}
        for fp in files:
            try:
                count = self.ingest_pdf(fp)
            except Exception as e:
                count = 0
                st.warning(f"⚠️ Failed to index {os.path.basename(fp)}: {e}")
            results[os.path.basename(fp)] = count
        return results

    def search(self, query: str, top_k: int = 12) -> List[dict]:
        """
        Semantic search over chunk embeddings.
        Returns: list of {text, source, page, title, paper_id}.
        """
        res = self.collection.query(query_texts=[query], n_results=top_k)
        docs: List[dict] = []
        if not res or not res.get("documents"):
            return docs

        for doc, meta in zip(res["documents"][0], res["metadatas"][0]):
            docs.append(
                {
                    "text": doc,
                    "source": meta["source"],
                    "page": meta["page"],
                    "title": meta["title"],
                    "paper_id": meta["paper_id"],
                }
            )
        return docs


def ingest_with_progress(index: PaperIndex, folder: str = PAPERS_DIR) -> Dict[str, Any]:
    """
    Ingest all PDFs in `folder` with a progress bar.

    Returns a rich result dict:
      {
        "files": {
          "docA.pdf": {"chunks": 12, "ok": True},
          "docB.pdf": {"chunks": 0,  "ok": False},
          ...
        },
        "totals": {"files": N, "ok_files": K, "chunks": C}
      }
    """
    os.makedirs(folder, exist_ok=True)
    files = [f for f in os.listdir(folder) if f.lower().endswith(".pdf")]

    out: Dict[str, Any] = {
        "files": {},
        "totals": {"files": len(files), "ok_files": 0, "chunks": 0},
    }

    if not files:
        st.warning("No PDFs found in the 'papers/' folder.")
        return out

    pbar = st.progress(0, text="Indexing PDFs...")
    step = 100 / max(1, len(files))

    for i, fname in enumerate(files, start=1):
        fp = os.path.join(folder, fname)
        chunks = 0
        ok = True
        try:
            chunks = index.ingest_pdf(fp)
        except Exception as e:
            ok = False
            st.warning(f"⚠️ Failed to index {fname}: {e}")

        out["files"][fname] = {"chunks": chunks, "ok": ok}
        if ok and chunks > 0:
            out["totals"]["ok_files"] += 1
            out["totals"]["chunks"] += chunks

        pbar.progress(min(int(i * step), 100), text=f"Indexed {i}/{len(files)} file(s)...")

    return out