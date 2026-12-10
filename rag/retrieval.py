"""Cosine retrieval over normalized vectors."""
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from config.settings import settings
from rag.embeddings import embed_texts

def retrieve(query: str, chunks: list[dict], vectors: np.ndarray, top_k: int | None = None, min_similarity: float | None = None) -> list[dict]:
    if not chunks or vectors.size == 0:
        return []
    scores = cosine_similarity(embed_texts([query]), vectors)[0]
    count = min(top_k or settings.top_k, len(chunks))
    indices = np.argsort(scores)[::-1][:count]
    threshold = settings.min_similarity if min_similarity is None else min_similarity
    return [{**chunks[int(i)], "similarity": float(scores[i])} for i in indices if scores[i] >= threshold]
