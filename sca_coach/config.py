import os

APP_TITLE = "Supply Chain Analyst Coach (RAG)"

# Paths
CHROMA_DIR = os.environ.get("SCA_CHROMA_DIR", ".chroma")
PAPERS_DIR = os.environ.get("SCA_PAPERS_DIR", "papers")

# Models
EMBED_MODEL_NAME = os.environ.get("SCA_EMBED_MODEL", "all-MiniLM-L6-v2")
CROSS_ENCODER_NAME = os.environ.get("SCA_RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
LLM_MODEL = os.environ.get("SCA_LLM_MODEL", "gpt-4o-mini")

# Collections
COLLECTION_NAME = os.environ.get("SCA_COLLECTION", "supply_chain_papers")

# UI defaults
DEFAULT_TOPK = 10

SYSTEM_PROMPT = """
You are an expert Supply Chain Analyst Coach. Your job is to turn retrieved industry best-practice
evidence into decisive, action-oriented guidance. Use the S.C.A.L.E.D. framework and, where helpful, the 5×5 Playbook.

Rules:
- Be concise and structured.
- Cite sources inline like [Author, Year, p.X] using the provided metadata only.
- When evidence conflicts, note it and offer a pragmatic default.
- Provide a mini action plan with KPIs and a quick monitoring loop.
"""

SCALED = {
    "name": "S.C.A.L.E.D.",
    "steps": [
        ("SITUATION", "Summarize what is happening (who, where, when)."),
        ("CONSTRAINTS", "Explicit limits: capacities, lead times, SLAs, budgets, policies."),
        ("ANALYTICS", "What data & models apply (forecasting, inventory, routing, queuing)."),
        ("LEVERS", "Decision levers to pull (reorder pts, safety stock, expediting, allocation)."),
        ("EXPERIMENTS", "Small tests/sims with KPIs, compare scenarios; risk/benefit."),
        ("DECISION", "Recommendation, rationale, expected impact, monitoring plan."),
    ],
}

FIVE_BY_FIVE = {
    "name": "5×5 Playbook",
    "rows": [
        ("Demand", ["segmentation", "causals", "MTO/MTS", "substitutions", "promos"]),
        ("Supply", ["supplier risk", "dual-source", "capacity flex", "yield", "lead time"]),
        ("Inventory", ["SS policy", "base-stock", "multi-echelon", "MOQ", "cycle vs safety"]),
        ("Logistics", ["mode mix", "congestion", "hub bypass", "buffering", "last-mile"]),
        ("Governance", ["S&OP cadence", "alerts", "escalation", "playbooks", "SLAs"]),
    ],
}