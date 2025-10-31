from typing import List

from sentence_transformers import SentenceTransformer

# Minimal wrapper for docling hybrid chunking using sentence-transformers embeddings


class STEmbedder:
    def __init__(self, model_name: str):
        self.model = SentenceTransformer(model_name)

    def __call__(self, texts: List[str]) -> List[List[float]]:
        return self.model.encode(texts, show_progress_bar=False, convert_to_numpy=False).tolist()


def hybrid_chunks(text: str, model_name: str, target_chars: int, overlap_chars: int) -> List[str]:
    from docling.chunking import HybridChunker  # type: ignore

    embedder = STEmbedder(model_name)
    chunker = HybridChunker(target_chars=target_chars, overlap_chars=overlap_chars, embedder=embedder)
    out = chunker.chunk(text)
    # normalize to list[str]
    if out and hasattr(out[0], "text"):
        return [c.text for c in out]
    return out
