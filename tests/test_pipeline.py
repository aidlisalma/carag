import sys
sys.path.insert(0, ".")

from src.retrieval.retriever import search
from src.confidence.reranker import rerank
from src.confidence.scorer import compute_score, get_label
from src.generation.llm import generate_with_logprobs
from src.confidence.consistency import consistency_score

query = "What are the most common techniques used in credential theft attacks?"

print("=== Retrieving ===")
chunks = search(query, top_k=20)
print(f"Retrieved {len(chunks)} chunks")

print("\n=== Reranking ===")
ranked = rerank(query, chunks, top_k=5)
for i, c in enumerate(ranked):
    print(f"  [{i+1}] reranker={c['reranker_score']} | source={c['source']} | {c['text'][:80]}...")

context = "\n\n".join(c["text"] for c in ranked)

print("\n=== Generating ===")
answer, logprob_score = generate_with_logprobs(query, context)
print(f"logprob_score: {logprob_score}")
print(f"\nAnswer:\n{answer}")

print("\n=== Consistency ===")
cscore = consistency_score(query, context, n=3)
print(f"consistency_score: {cscore}")

vector_sim = ranked[0]["distance"] if "distance" in ranked[0] else ranked[0].get("score", 0.5)
reranker_score = ranked[0]["reranker_score"]

final = compute_score(vector_sim, reranker_score, logprob_score, cscore)
label = get_label(final, max_reranker=reranker_score)

print(f"\n=== Final Score ===")
print(f"  vector_sim:        {vector_sim}")
print(f"  reranker_score:    {reranker_score}")
print(f"  logprob_score:     {logprob_score}")
print(f"  consistency_score: {cscore}")
print(f"  FINAL: {final} → {label}")
