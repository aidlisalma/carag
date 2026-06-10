from src.dto import QueryResponse, ConfidenceResult, ConfidenceSignals
from src.retrieval.retriever import search
from src.confidence.reranker import rerank
from src.generation.llm import generate_with_logprobs
from src.confidence.consistency import consistency_score
from src.confidence.scorer import compute_score, get_label
from src.config import TOP_K_RETRIEVAL, TOP_K_RERANK


def run_query(q: str) -> QueryResponse:
    chunks = search(q, top_k=TOP_K_RETRIEVAL)
    ranked = rerank(q, chunks, top_k=TOP_K_RERANK)

    context = "\n\n".join(f"[{c['source'].upper()}]\n{c['text']}" for c in ranked)

    answer, logprob_score = generate_with_logprobs(q, context)
    cscore = consistency_score(q, context, n=3)

    vector_sim = ranked[0]["score"]
    reranker_score = ranked[0]["reranker_score"]

    final = compute_score(vector_sim, reranker_score, logprob_score, cscore)
    label = get_label(final, max_reranker=reranker_score)

    sources = list(dict.fromkeys(c["source"] for c in ranked))

    return QueryResponse(
        answer=answer,
        confidence=ConfidenceResult(
            score=final,
            label=label,
            signals=ConfidenceSignals(
                vector_sim=vector_sim,
                reranker_score=reranker_score,
                logprob_score=logprob_score,
                consistency_score=cscore,
            ),
        ),
        sources=sources,
    )
