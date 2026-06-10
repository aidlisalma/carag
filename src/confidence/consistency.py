import numpy as np
from sentence_transformers import SentenceTransformer

from src.generation.llm import generate

_model = None


def _get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
    return _model


def consistency_score(query, context, n=3):
    answers = []
    for _ in range(n):
        try:
            answer = generate(query, context, temperature=0.7)
            answers.append(answer)
        except Exception:
            pass

    if len(answers) < 2:
        return 0.5

    model = _get_model()
    embeddings = model.encode(answers, normalize_embeddings=True)

    sims = []
    for i in range(len(embeddings)):
        for j in range(i + 1, len(embeddings)):
            sims.append(float(np.dot(embeddings[i], embeddings[j])))

    return round(sum(sims) / len(sims), 4)
