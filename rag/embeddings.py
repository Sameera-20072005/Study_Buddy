"""Cached sentence-transformer embeddings."""
from functools import lru_cache
import numpy as np
from sentence_transformers import SentenceTransformer
from config.settings import settings

@lru_cache(maxsize=2)
def _model(name: str) -> SentenceTransformer:
    return SentenceTransformer(name)

def embed_texts(texts: list[str]) -> np.ndarray:
    if not texts:
        return np.empty((0, 0), dtype=np.float32)
    return np.asarray(_model(settings.embedding_model).encode(texts, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32)
