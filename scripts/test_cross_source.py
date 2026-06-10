import sys
sys.path.insert(0, ".")

from collections import Counter

from src.retrieval.retriever import search
from src.confidence.reranker import rerank
from src.confidence.scorer import compute_score, get_label
from src.generation.llm import generate_with_logprobs
from src.confidence.consistency import consistency_score

query = (
    "An attacker exploits a web application vulnerability to gain initial access, "
    "then escalates privileges to steal credentials. "
    "What OWASP categories describe the entry point, which MITRE techniques are used, "
    "and what NIST 800-53 controls would mitigate this attack chain?"
)

print(f"Query:\n{query}\n")

print("=== Retrieving ===")
chunks = search(query, top_k=20)
source_counts = Counter(c["source"] for c in chunks)
print(f"Retrieved {len(chunks)} chunks: {dict(source_counts)}")

print("\n=== Reranking ===")
ranked = rerank(query, chunks, top_k=5)
source_counts_ranked = Counter(c["source"] for c in ranked)
print(f"Top 5 sources: {dict(source_counts_ranked)}")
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

cross_source = len(source_counts_ranked) >= 2
print(f"\n  Cross-source hit: {'YES ✓' if cross_source else 'NO — all from one source'}")
