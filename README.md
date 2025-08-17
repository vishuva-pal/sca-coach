# Supply Chain Analyst Coach (RAG)

A focused Retrieval-Augmented Generation app that helps supply chain analysts stay systematic under pressure.  
It retrieves evidence from **industry best-practice PDFs**, then answers using a structured framework (S.C.A.L.E.D. + 5×5), with citations.

## Features
- Local PDF ingestion (`papers/`) → persistent vector DB (Chroma)
- SentenceTransformer embeddings (`all-MiniLM-L6-v2`)  
- Optional CrossEncoder reranking
- LLM-powered answers (OpenAI) with fallback structured mode
- Minimal UI: clear ingest status (`✅ 2 / 2 documents indexed`)

## Quickstart
```bash
git clone https://github.com/vishuva-pal/sca-coach.git
cd sca-coach
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env  # add OPENAI_API_KEY if you want LLM answers
mkdir -p papers
streamlit run app.py

---

# Initialize & push to GitHub (commands)
```bash
mkdir sca-coach && cd sca-coach
# add the files above here…

git init
git add .
git commit -m "Initial commit: Supply Chain Analyst Coach (RAG) – modular app"
# create repo on GitHub (replace URL)
git remote add origin https://github.com/<your-username>/sca-coach.git
git branch -M main
git push -u origin main
