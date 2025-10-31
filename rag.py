from typing import List, Tuple

from config import AppConfig
from extract import extract_text_with_docling
from chunking import hybrid_chunks
from vector_store import add_chunks, search, clear as clear_vs

try:
    from ollama import Client as OllamaClient
except Exception:  # keep optional
    OllamaClient = None  # type: ignore


def ingest_files(cfg: AppConfig, files: List[Tuple[str, bytes]]) -> int:
    total = 0
    for name, data in files:
        text = extract_text_with_docling(name, data)
        parts = hybrid_chunks(
            text=text,
            model_name=cfg.embedding_model,
            target_chars=cfg.target_chunk_chars,
            overlap_chars=cfg.overlap_chars,
        )
        rows = [{"text": p, "metadata": {"source": name, "len": len(p)}} for p in parts]
        if rows:
            total += add_chunks(cfg, rows)
    return total


def _ollama_answer(cfg: AppConfig, prompt: str) -> str:
    if OllamaClient is None:
        return "Ollama client not available."
    client = OllamaClient(host=cfg.ollama_base_url) if cfg.ollama_base_url else OllamaClient()
    resp = client.chat(
        model=cfg.ollama_model,
        messages=[
            {"role": "system", "content": "You are a poultry farming assistant."},
            {"role": "user", "content": prompt},
        ],
        options={"temperature": 0.2},
    )
    return resp.get("message", {}).get("content", "")


def build_prompt(contexts: List[dict], question: str) -> str:
    ctx = "\n\n".join([c.get("text", "") for c in contexts])
    return (
        "Use the context to answer strictly about poultry farming. Be concise.\n\n"
        f"Context:\n{ctx}\n\nQuestion: {question}\n\nAnswer:"
    )


def ask_rag(cfg: AppConfig, question: str):
    hits = search(cfg, question, cfg.top_k)
    prompt = build_prompt(hits, question)
    answer = _ollama_answer(cfg, prompt)
    return answer, hits


def clear_db(cfg: AppConfig):
    clear_vs(cfg)
