import re
from typing import List

import streamlit as st

try:
    from sentence_transformers import CrossEncoder
    RERANK_AVAILABLE = True
except Exception:
    RERANK_AVAILABLE = False

from .config import SYSTEM_PROMPT

class Reranker:
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.ok = False
        if RERANK_AVAILABLE:
            try:
                self.model = CrossEncoder(model_name)
                self.ok = True
            except Exception:
                self.ok = False

    def rerank(self, query: str, docs: List[dict], top_k: int = 8) -> List[dict]:
        if not self.ok or not docs:
            return docs[:top_k]
        pairs = [(query, d["text"]) for d in docs]
        scores = self.model.predict(pairs)
        ranked = sorted(zip(docs, scores), key=lambda x: float(x[1]), reverse=True)
        return [d for d, _ in ranked[:top_k]]

def format_citations(docs: List[dict]) -> str:
    lines = []
    for i, d in enumerate(docs, 1):
        base = d["source"].rsplit(".", 1)[0]
        year_match = re.search(r"(19|20)\d{2}", base)
        year = year_match.group(0) if year_match else "n.d."
        lines.append(f"[{i}] {base} (p.{d['page']}, {year})")
    return "\n".join(lines)

def build_prompt(query: str, docs: List[dict], mode: str = "Crisis") -> str:
    header = f"Mode: {mode}. Question: {query}\n\n"
    header += "Use retrieved evidence below. Then answer using S.C.A.L.E.D., with a crisp action plan and KPIs.\n"
    context_lines = []
    for i, d in enumerate(docs, 1):
        context_lines.append(
            f"[Doc {i}] Title: {d['title']}\n"
            f"Source: {d['source']} | Page: {d['page']}\n"
            f"Excerpt: {d['text']}\n"
        )
    cite_block = format_citations(docs)
    return f"{header}\n=== Evidence ===\n" + "\n\n".join(context_lines) + f"\n=== Cite as ===\n{cite_block}\n\nAnswer now:"

def fallback_structured_answer(query: str, docs: List[dict]) -> str:
    if not docs:
        return "No documents retrieved. Add PDFs to the papers/ folder and click Ingest."
    key_points = []
    for d in docs[:3]:
        parts = re.split(r"(?<=[.!?])\s+", d["text"])
        key_points.extend(parts[:2])
    key_points = [p.strip() for p in key_points if p.strip()]
    cites = format_citations(docs[:3])
    return (
        "S.C.A.L.E.D. (fallback)\n"
        f"SITUATION: {query}\n"
        "CONSTRAINTS: Not inferred in fallback mode.\n"
        "ANALYTICS: Consider demand/inventory/logistics models supported by evidence.\n"
        "LEVERS: Adjust safety stock, expedite critical SKUs, re-allocate capacity.\n"
        "EXPERIMENTS: Simulate two scenarios and compare service level, OTIF, cost.\n"
        "DECISION: Choose the option maximizing service subject to cost cap.\n\n"
        "Key Evidence:\n- " + "\n- ".join(key_points[:6]) + "\n\n"
        f"Citations:\n{cites}"
    )
