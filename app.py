# app.py
import streamlit as st
from sca_coach.config import APP_TITLE
from sca_coach.indexing import PaperIndex, ingest_with_progress
from sca_coach.retrieval import Reranker, build_prompt, fallback_structured_answer
from sca_coach.llm import llm_complete
from sca_coach.ui import render_sidebar, render_frameworks_panel, render_context_block
from sca_coach.config import DEFAULT_TOPK

st.set_page_config(page_title=APP_TITLE, page_icon="📦", layout="wide")
st.title(APP_TITLE)
st.caption("RAG over your supply-chain best-practice library with structured, stress-resilient reasoning.")

# Create index (client + collection)
index = PaperIndex()

# Sidebar controls (with minimal “checkmark count” design)
opts = render_sidebar(index)

# Ingest action (kept here so it’s easy to find)
if opts.get("do_ingest"):
    with st.spinner("Indexing PDFs..."):
        results = ingest_with_progress(index)
    tot = results["totals"]
    st.sidebar.markdown(f"### ✅ {tot['ok_files']} / {tot['files']} documents indexed")
    st.sidebar.caption(f"{tot['chunks']} total chunks")

    if results["files"]:
        st.sidebar.write("**Ingest log**")
        for fname, info in results["files"].items():
            mark = "✅" if (info["ok"] and info["chunks"] > 0) else "❌"
            st.sidebar.write(f"{mark} {fname} ({info['chunks']} chunks)")

st.divider()
st.subheader("Chat")

query = st.chat_input(
    "Ask a supply chain question (e.g., 'Safety stock policy for volatile demand and port congestion?')"
)

if query:
    with st.spinner("Retrieving evidence..."):
        docs = index.search(query, top_k=opts.get("topk", DEFAULT_TOPK))
        if opts.get("use_rerank"):
            rr = Reranker()
            docs = rr.rerank(query, docs, top_k=min(8, opts.get("topk", DEFAULT_TOPK)))

    if not docs:
        st.warning("No results. Ingest PDFs first or broaden your query.")
    else:
        render_context_block(docs)
        prompt = build_prompt(query, docs, mode=opts.get("mode", "Crisis"))
        answer = llm_complete(prompt)
        if not answer:
            st.info("No LLM key detected or call failed – showing fallback structured summary.")
            answer = fallback_structured_answer(query, docs)
        st.chat_message("assistant").markdown(answer)

        render_frameworks_panel()

st.divider()
st.subheader("How this helps under pressure")
st.markdown(
    """
- **Forces structure**: S.C.A.L.E.D. keeps focus on constraints, levers, decisions.  
- **Evidence-first**: Retrieves cited passages from your best-practice library.  
- **Fast mode**: Crisis mode limits verbosity while preserving actionability.  
- **Repeatable**: Same question + corpus → consistent structure for reviews.
    """
)
