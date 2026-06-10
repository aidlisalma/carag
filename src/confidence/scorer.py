from src.config import CONFIDENCE_HIGH, CONFIDENCE_MEDIUM, RERANKER_GATE


WEIGHTS = {
    "vector_sim":        0.25,
    "reranker_score":    0.35,
    "logprob_score":     0.25,
    "consistency_score": 0.15,
}


def compute_score(vector_sim, reranker_score, logprob_score=0.5, consistency_score=0.5):
    raw = (
        WEIGHTS["vector_sim"]        * vector_sim +
        WEIGHTS["reranker_score"]    * reranker_score +
        WEIGHTS["logprob_score"]     * logprob_score +
        WEIGHTS["consistency_score"] * consistency_score
    )
    return round(max(0.0, min(1.0, raw)), 4)


def get_label(score, max_reranker=None):
    if max_reranker is not None and max_reranker < RERANKER_GATE:
        return "LOW"
    if score >= CONFIDENCE_HIGH:
        return "HIGH"
    if score >= CONFIDENCE_MEDIUM:
        return "MEDIUM"
    return "LOW"