import os
import shutil
import streamlit as st
from typing import Dict, Any, List

from .config import EMBED_MODEL_NAME, DEFAULT_TOPK, PAPERS_DIR, CHROMA_DIR
from .config import SCALED, FIVE_BY_FIVE

def render_sidebar(index) -> Dict[str, Any]:
    st.sidebar.header("Setup")
    st.sidebar.write("Place **industry best-practice PDFs** in `papers/`, then click **Ingest Papers**.")
    do_ingest = st.sidebar.button("Ingest Papers", use_container_width=True)

    # Minimal reset button
    if st.sidebar.button("Reset Index (clear all docs)", type="primary"):
        try:
            shutil.rmtree(CHROMA_DIR)
            os.makedirs(CHROMA_DIR, exist_ok=True)
            st.sidebar.success("Index cleared. Re-ingest to start fresh.")
        except Exception as e:
            st.sidebar.error(f"Failed to clear index: {e}")

    mode = st.sidebar.radio("Answer Mode", ["Crisis", "Deep"], index=0)
    topk = st.sidebar.slider("Retrieve k", 4, 20, DEFAULT_TOPK)
    use_rerank = st.sidebar.checkbox("Rerank (CrossEncoder)", value=True, help="Improves relevance; may download small model.")

    st.sidebar.divider()
    st.sidebar.caption("Embedding model:")
    st.sidebar.code(EMBED_MODEL_NAME)
    st.sidebar.caption("Vector store: Chroma (persisted)")
    return {"mode": mode, "topk": topk, "use_rerank": use_rerank, "do_ingest": do_ingest}

def render_frameworks_panel():
    with st.expander("Frameworks"):
        st.markdown("**S.C.A.L.E.D.**")
        for k, v in SCALED["steps"]:
            st.write(f"- **{k}**: {v}")
        st.markdown("**5×5 Playbook**")
        for row, items in FIVE_BY_FIVE["rows"]:
            st.write(f"- **{row}**: {', '.join(items)}")

def render_context_block(docs: List[dict]):
    with st.expander("Retrieved context (top)"):
        for i, d in enumerate(docs, 1):
            st.markdown(f"**{i}. {d['title']}** — {d['source']} (p.{d['page']})")
            st.write(d["text"])
            st.caption(f"paper_id: {d['paper_id']}")
