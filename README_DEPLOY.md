# Streamlit Poultry Farming RAG with Ollama + Docling + HuggingFace + LanceDB

This is a minimal RAG app:
- Ingests files (PDF, TXT, MD). Prefers Docling for extraction, falls back to PyPDF/plain text.
- Chunks text, embeds with `sentence-transformers/all-MiniLM-L6-v2`.
- Stores vectors in LanceDB.
- Queries via Ollama.
- UI: Streamlit.

## Quick start (local)
1) Install deps
```
pip install -r requirements.txt
```
2) Start Ollama and pull a small model (example):
```
ollama serve
ollama pull llama3.1:8b
```
3) Run app
```
streamlit run app.py
```

## Deploy on Render
Render cannot host Ollama directly on a standard Python service. Deploy this Streamlit app to Render and set `OLLAMA_BASE_URL` to a reachable Ollama server (e.g., a VM you control). The app will call that endpoint.

- Create a new Web Service from this repo.
- Use `render.yaml` for build/run config.
- Set env vars:
  - `OLLAMA_BASE_URL`: e.g., `https://your-ollama-host:11434`
  - `OLLAMA_MODEL`: e.g., `llama3.1:8b` (default used if unset)
  - `EMBEDDING_MODEL`: optional, defaults to `sentence-transformers/all-MiniLM-L6-v2`
  - `DOMAIN_PDF_URL`: defaults to FAO poultry guide PDF

## Notes
- The LanceDB database is created under `db/` by default. It’s ephemeral on Render free tier; seed before deploy if needed or allow uploads in the UI.
- Keep uploads small for quick indexing.
