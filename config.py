from pydantic import BaseModel, Field, field_validator
import os
from typing import Optional


class AppConfig(BaseModel):
    # Core models
    ollama_base_url: Optional[str] = Field(default=os.getenv("OLLAMA_BASE_URL"))
    ollama_model: str = Field(default=os.getenv("OLLAMA_MODEL", "llama3.1:8b"))

    # Embedding via LanceDB's built-in registry (Sentence Transformers)
    embedding_backend: str = Field(default=os.getenv("EMBEDDING_BACKEND", "sentence-transformers"))
    embedding_model: str = Field(default=os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"))

    # Knowledge source (default: FAO poultry PDF)
    domain_pdf_url: str = Field(default=os.getenv("DOMAIN_PDF_URL", "https://openknowledge.fao.org/server/api/core/bitstreams/73edfce9-c9a1-4814-b907-d86917967ed3/content"))

    # Storage
    db_dir: str = Field(default=os.getenv("DB_DIR", "db"))

    # Retrieval
    top_k: int = Field(default=5)

    # Chunking
    target_chunk_chars: int = Field(default=900)
    overlap_chars: int = Field(default=150)

    @field_validator("top_k", "target_chunk_chars", "overlap_chars")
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
