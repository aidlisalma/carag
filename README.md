# CARAG

Confidence-Aware Adaptive RAG for cybersecurity knowledge retrieval. Answers questions grounded in MITRE ATT&CK, OWASP Top 10, and NIST 800-53, with a 4-signal confidence score on every response.

## Pipeline

```
Query → Retrieval → Reranking → Generation → Confidence Scoring
```

1. **Retrieval** — dense semantic search with BGE-M3 embeddings over a ChromaDB vector store (top-20 candidates)
2. **Reranking** — cross-encoder (`ms-marco-MiniLM-L-6-v2`) scores and re-orders candidates with cross-source diversity
3. **Generation** — Llama 3.1:8b via Ollama, with XML-structured prompts and logprob extraction
4. **Confidence scoring** — weighted combination of 4 signals

## Confidence Scoring

Each response carries a score ∈ [0, 1] and a label (HIGH / MEDIUM / LOW):

| Signal | Weight | Source |
|---|---|---|
| Vector similarity | 0.25 | ChromaDB cosine distance |
| Reranker score | 0.35 | Cross-encoder sigmoid output |
| Logprob score | 0.25 | Mean token log-probability |
| Consistency score | 0.15 | Pairwise cosine similarity across 3 samples |

## Project structure

```
src/
  ingestion/     parsers, chunker, indexer
  retrieval/     semantic search (BGE-M3 + ChromaDB)
  confidence/    reranker, consistency scorer, confidence scorer
  generation/    LLM client (Ollama / Groq)
  api/           FastAPI endpoint
  dashboard/     Streamlit UI
  config.py      all environment variables
  dto.py         shared Pydantic models
```

## Knowledge bases

- [MITRE ATT&CK](https://attack.mitre.org/)
- [OWASP Top 10](https://owasp.org/www-project-top-ten/)
- [NIST SP 800-53 Rev 5](https://csrc.nist.gov/publications/detail/sp/800-53/rev-5/final)

## Inspired by

- Lewis et al., 2020 — *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*
- Asai et al., 2023 — *Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection*
- Es et al., 2023 — *RAGAS: Automated Evaluation of Retrieval Augmented Generation*
- Carbonell & Goldstein, 1998 — *The Use of MMR, Diversity-Based Reranking for Reordering Documents*
- Izacard & Grave, 2021 — *Leveraging Passage Retrieval with Generative Models for Open Domain QA*

## Running

Requires Docker with NVIDIA GPU support.

```bash
# Start all services
docker compose up -d

# Pull the model (first run only)
docker exec -it carag-ollama-1 ollama pull llama3.1:8b

# Download and index the corpus (first run only)
docker compose run --rm carag python scripts/download_data.py
docker compose run --rm carag python src/ingestion/indexer.py
```

API at `http://localhost:8000` — dashboard at `http://localhost:8501`.
