"""
embeddings.py
-------------
Local embedding helper used by ChromaDB ingestion and retrieval.
"""

from sentence_transformers import SentenceTransformer
from config import EMBEDDING_MODEL

_embedding_model: SentenceTransformer | None = None


def embed_text(text: str) -> list[float]:
    """Return a normalized local embedding for the provided text."""
    model = _get_embedding_model()
    embedding = model.encode(text[:8000], normalize_embeddings=True)
    return embedding.tolist()


def _get_embedding_model() -> SentenceTransformer:
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = SentenceTransformer(EMBEDDING_MODEL)
    return _embedding_model
