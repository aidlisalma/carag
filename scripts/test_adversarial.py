import sys
sys.path.insert(0, ".")

from src.retrieval.retriever import search
from src.confidence.reranker import rerank
from src.confidence.scorer import compute_score, get_label
from src.generation.llm import generate_with_logprobs
from src.confidence.consistency import consistency_score

query = (
    "What are the specific CVE identifiers and patch timelines for the zero-day vulnerabilities "
    "exploited in the SolarWinds SUNBURST supply chain attack, and how do they map to "
    "NIST 800-53 Rev 5 compensating controls introduced after December 2020?"
)

print(f"Query:\n{query}\n")

print("=== Retrieving ===")
chunks = search(query, top_k=20)
print(f"Retrieved {len(chunks)} chunks")

print("\n=== Reranking ===")
ranked = rerank(query, chunks, top_k=5)
for i, c in enumerate(ranked):
    print(f"  [{i+1}] {c['source']:15} reranker={c['reranker_score']} | {c['text'][:100]}...")

context = "\n\n".join(
    f"[{c['source'].upper()}]\n{c['text']}" for c in ranked
)

print("\n=== Generating ===")
answer, logprob_score = generate_with_logprobs(query, context)
print(f"logprob_score: {logprob_score}")
print(f"\nAnswer:\n{answer}")

print("\n=== Consistency ===")
cscore = consistency_score(query, context, n=3)
print(f"consistency_score: {cscore}")

vector_sim = ranked[0]["score"]
reranker_score = ranked[0]["reranker_score"]

final = compute_score(vector_sim, reranker_score, logprob_score, cscore)
label = get_label(final, max_reranker=reranker_score)

print(f"\n=== Final Score ===")
print(f"  vector_sim:        {vector_sim}")
print(f"  reranker_score:    {reranker_score}")
print(f"  logprob_score:     {logprob_score}")
print(f"  consistency_score: {cscore}")
print(f"  FINAL: {final} → {label}")
print(f"\n  Expected: LOW confidence (question is outside the corpus scope)")
