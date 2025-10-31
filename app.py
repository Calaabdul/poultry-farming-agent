import os
from typing import List, Tuple

import streamlit as st

from config import AppConfig
from rag import ingest_files, ask_rag, clear_db


def get_cfg_from_state() -> AppConfig:
    return AppConfig(
        ollama_base_url=st.session_state.get("ollama_base_url") or None,
        ollama_model=st.session_state.get("ollama_model", os.getenv("OLLAMA_MODEL", "llama3.1:8b")),
        embedding_backend=os.getenv("EMBEDDING_BACKEND", "sentence-transformers"),
        embedding_model=st.session_state.get(
            "embedding_model", os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
        ),
        db_dir=st.session_state.get("db_dir", os.getenv("DB_DIR", "db")),
        top_k=st.session_state.get("top_k", 5),
        target_chunk_chars=st.session_state.get("target_chunk_chars", 900),
        overlap_chars=st.session_state.get("overlap_chars", 150),
    )


def sidebar():
    st.sidebar.header("Settings")
    st.sidebar.text_input(
        "OLLAMA Base URL",
        key="ollama_base_url",
        value=os.getenv("OLLAMA_BASE_URL", ""),
        placeholder="http://localhost:11434",
    )
    st.sidebar.text_input(
        "OLLAMA Model", key="ollama_model", value=os.getenv("OLLAMA_MODEL", "llama3.1:8b")
    )
    st.sidebar.text_input(
        "Embedding Model",
        key="embedding_model",
        value=os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
    )
    st.sidebar.text_input("DB Directory", key="db_dir", value=os.getenv("DB_DIR", "db"))
    st.sidebar.number_input("Top K", key="top_k", min_value=1, max_value=20, value=5)
    st.sidebar.number_input("Target Chunk Chars", key="target_chunk_chars", min_value=200, max_value=3000, value=900)
    st.sidebar.number_input("Overlap Chars", key="overlap_chars", min_value=0, max_value=800, value=150)

    if st.sidebar.button("Clear DB"):
        cfg = get_cfg_from_state()
        clear_db(cfg)
        st.sidebar.success("Cleared LanceDB table.")


def main():
    st.set_page_config(page_title="Poultry RAG", page_icon="🐔", layout="wide")
    st.title("Poultry Farming RAG (Ollama + LanceDB)")

    sidebar()

    st.subheader("Ingest Documents")
    uploads = st.file_uploader(
        "Upload PDFs / TXT / MD", type=["pdf", "txt", "md"], accept_multiple_files=True
    )

    default_url = os.getenv(
        "DOMAIN_PDF_URL",
        "https://openknowledge.fao.org/server/api/core/bitstreams/73edfce9-c9a1-4814-b907-d86917967ed3/content",
    )
    url = st.text_input("Or provide a PDF URL to fetch and index", value=default_url)
    col1, col2 = st.columns(2)
    with col1:
        if st.button("Index Files") and uploads:
            cfg = get_cfg_from_state()
            pairs: List[Tuple[str, bytes]] = [(u.name, u.getvalue()) for u in uploads]
            count = ingest_files(cfg, pairs)
            st.success(f"Indexed {count} chunks.")
    with col2:
        if st.button("Fetch & Index URL") and url.strip():
            import requests
            cfg = get_cfg_from_state()
            r = requests.get(url.strip(), timeout=30)
            r.raise_for_status()
            name = url.split("/")[-1] or "download.pdf"
            count = ingest_files(cfg, [(name, r.content)])
            st.success(f"Indexed {count} chunks from URL.")

    st.subheader("Ask a question")
    question = st.text_input("Question", placeholder="e.g., Best broiler feed for week 3?")
    if st.button("Ask") and question.strip():
        cfg = get_cfg_from_state()
        with st.spinner("Thinking..."):
            answer, hits = ask_rag(cfg, question)
        st.markdown("### Answer")
        st.write(answer)
        if hits:
            st.markdown("### Sources")
            for h in hits:
                st.markdown(f"- {h.get('source', 'unknown')} (score: {h.get('score', '')})")


if __name__ == "__main__":
    main()
