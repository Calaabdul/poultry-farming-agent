import os
import io
from typing import Any, List, Optional, Tuple
from functools import lru_cache

import lancedb
from lancedb.pydantic import LanceModel, Vector
from pydantic import BaseModel, Field, HttpUrl, field_validator
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader

try:
    from ollama import Client as OllamaClient
except Exception:  # pragma: no cover - optional import guard
    OllamaClient = None  # type: ignore


class AppConfig(BaseModel):
    ollama_base_url: Optional[str] = Field(default=os.getenv("OLLAMA_BASE_URL"))
    ollama_model: str = Field(default=os.getenv("OLLAMA_MODEL", "llama3.1:8b"))
    embedding_model: str = Field(
        default=os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    )
    db_dir: str = Field(default=os.getenv("DB_DIR", "db"))
    top_k: int = Field(default=5)
    chunk_size: int = Field(default=800)
    chunk_overlap: int = Field(default=120)

    @field_validator("top_k", "chunk_size", "chunk_overlap")
    @classmethod
    def must_be_positive(cls, v: int) -> int:
        if v <= 0:
            raise ValueError("must be > 0")
        return v

    @field_validator("ollama_base_url")
    @classmethod
    def normalize_base_url(cls, v: Optional[str]) -> Optional[str]:
        if v is None or v.strip() == "":
            return None
        return v.rstrip("/")


class ChunkRow(LanceModel):
    vector: Vector(384)
    text: str
    source: Optional[str] = None
    metadata: dict = Field(default_factory=dict)


def ensure_db(cfg: AppConfig):
    os.makedirs(cfg.db_dir, exist_ok=True)
    db = lancedb.connect(cfg.db_dir)
    # Create table if missing
    if "chunks" not in db.table_names():
        db.create_table("chunks", schema=ChunkRow)
    return db


def clear_db(cfg: AppConfig) -> None:
    db = lancedb.connect(cfg.db_dir)
    if "chunks" in db.table_names():
        db.drop_table("chunks")


@lru_cache(maxsize=1)
def get_embedder(model_name: str) -> SentenceTransformer:
    return SentenceTransformer(model_name)


def embed_texts(texts: List[str], model_name: str) -> List[List[float]]:
    emb = get_embedder(model_name)
    return emb.encode(texts, show_progress_bar=False, convert_to_numpy=False).tolist()


def _read_pdf_bytes(data: bytes) -> str:
    reader = PdfReader(io.BytesIO(data))
    pages = [p.extract_text() or "" for p in reader.pages]
    return "\n".join(pages)


def try_docling_extract(file_name: str, data: bytes) -> Optional[str]:
    """Attempt extraction with docling; return None if unavailable or fails."""
    try:
        # Keeping this generic to avoid tight coupling to docling internals.
        # If docling is installed and provides a simple extract API, try it.
        from importlib import import_module

        # Heuristic: look for a generic PDF/Text extractor in docling
        if file_name.lower().endswith(".pdf"):
            # If docling exposes a PDF parser, try to use it
            try:
                mod = import_module("docling.pdf")
                if hasattr(mod, "extract_text"):
                    return mod.extract_text(io.BytesIO(data))  # type: ignore[attr-defined]
            except Exception:
                pass
        # Fallback: allow other formats later
    except Exception:
        pass
    return None


def extract_text_from_upload(file_name: str, data: bytes) -> str:
    # 1) Try docling
    docling_txt = try_docling_extract(file_name, data)
    if docling_txt:
        return docling_txt

    # 2) Fallbacks
    lower = file_name.lower()
    if lower.endswith(".pdf"):
        return _read_pdf_bytes(data)
    else:
        try:
            return data.decode("utf-8", errors="ignore")
        except Exception:
            return ""


def chunk_text(text: str, size: int, overlap: int) -> List[str]:
    if not text:
        return []
    chunks: List[str] = []
    start = 0
    length = len(text)
    while start < length:
        end = min(start + size, length)
        chunk = text[start:end]
        chunks.append(chunk.strip())
        if end == length:
            break
        start = max(0, end - overlap)
    # remove empties
    return [c for c in chunks if c]


def ingest_files(cfg: AppConfig, files: List[Tuple[str, bytes]]) -> int:
    db = ensure_db(cfg)
    tbl = db.open_table("chunks")
    total = 0
    for name, data in files:
        raw_text = extract_text_from_upload(name, data)
        chunks = chunk_text(raw_text, cfg.chunk_size, cfg.chunk_overlap)
        if not chunks:
            continue
        vectors = embed_texts(chunks, cfg.embedding_model)
        rows = [
            ChunkRow(vector=v, text=t, source=name, metadata={"len": len(t)})
            for t, v in zip(chunks, vectors)
        ]
        if rows:
            tbl.add(rows)
            total += len(rows)
    return total


def search_chunks(cfg: AppConfig, query: str) -> List[dict]:
    db = ensure_db(cfg)
    tbl = db.open_table("chunks")
    qvec = embed_texts([query], cfg.embedding_model)[0]
    try:
        results = tbl.search(qvec).limit(cfg.top_k).to_list()
    except Exception:
        results = []
    return results


def build_prompt(contexts: List[dict], question: str) -> str:
    context_text = "\n\n".join([c.get("text", "") for c in contexts])
    prompt = (
        "You are a poultry farming consultant. Use the provided context to answer the question.\n"
        "Be concise and practical.\n\n"
        f"Context:\n{context_text}\n\n"
        f"Question: {question}\n\n"
        "Answer:"
    )
    return prompt


def answer_with_ollama(cfg: AppConfig, prompt: str) -> str:
    if OllamaClient is None:
        return "Ollama client not available. Install and configure ollama."
    try:
        client = OllamaClient(host=cfg.ollama_base_url) if cfg.ollama_base_url else OllamaClient()
        resp = client.chat(
            model=cfg.ollama_model,
            messages=[
                {"role": "system", "content": "You are a helpful poultry farming assistant."},
                {"role": "user", "content": prompt},
            ],
            options={"temperature": 0.2},
        )
        return resp.get("message", {}).get("content", "")
    except Exception as e:
        return f"Error calling Ollama: {e}"


def rag_answer(cfg: AppConfig, question: str) -> tuple[str, List[dict]]:
    hits = search_chunks(cfg, question)
    prompt = build_prompt(hits, question)
    answer = answer_with_ollama(cfg, prompt)
    return answer, hits
