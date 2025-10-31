import os
from typing import List, Dict, Any

import lancedb
from lancedb.embeddings import get_registry

from config import AppConfig


def _embedding_function(cfg: AppConfig):
    registry = get_registry()
    return registry.get(cfg.embedding_backend).create(cfg.embedding_model)


def get_table(cfg: AppConfig):
    os.makedirs(cfg.db_dir, exist_ok=True)
    db = lancedb.connect(cfg.db_dir)
    name = "chunks"
    if name in db.table_names():
        return db.open_table(name)
    emb_fn = _embedding_function(cfg)
    # Create empty table with embedding fn; we will add rows later
    return db.create_table(name, data=[], mode="create", embeddings=emb_fn, embedding_source_column="text")


def add_chunks(cfg: AppConfig, rows: List[Dict[str, Any]]) -> int:
    tbl = get_table(cfg)
    # Each row should have {text, metadata}; embeddings computed automatically from text
    tbl.add(rows)
    return len(rows)


def search(cfg: AppConfig, query: str, k: int):
    tbl = get_table(cfg)
    return tbl.search(query).limit(k).to_list()


def clear(cfg: AppConfig):
    db = lancedb.connect(cfg.db_dir)
    if "chunks" in db.table_names():
        db.drop_table("chunks")
