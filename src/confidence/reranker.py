import math
from sentence_transformers import CrossEncoder

from src.config import RERANKER_MODEL

_reranker = None


def _get_reranker():
    global _reranker
    if _reranker is None:
        _reranker = CrossEncoder(RERANKER_MODEL, device="cpu")
    return _reranker


def _sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))


def rerank(query, chunks, top_k=5):
    reranker = _get_reranker()

    pairs = [[query, c["text"]] for c in chunks]
    raw_scores = reranker.predict(pairs)

    scored = sorted(
        zip(chunks, raw_scores),
        key=lambda x: x[1],
        reverse=True,
    )

    results = []
    for chunk, raw in scored[:top_k]:
        results.append({
            **chunk,
            "reranker_score": round(_sigmoid(float(raw)), 4),
        })

    return results
