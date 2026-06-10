import chromadb
from sentence_transformers import SentenceTransformer

from src.config import CHROMA_DIR, EMBED_MODEL
from src.ingestion.indexer import COLLECTION_NAME

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

_model = None
_collection = None


def _get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBED_MODEL, device="cpu")
    return _model


def _get_collection():
    global _collection
    if _collection is None:
        client = chromadb.PersistentClient(path=CHROMA_DIR)
        _collection = client.get_collection(name=COLLECTION_NAME)
    return _collection


def search(query, top_k=5, source_filter=None):
    model = _get_model()
    collection = _get_collection()

    embedding = model.encode(
        BGE_QUERY_PREFIX + query,
        normalize_embeddings=True,
    ).tolist()

    where = {"source": source_filter} if source_filter else None

    results = collection.query(
        query_embeddings=[embedding],
        n_results=top_k,
        where=where,
        include=["documents", "metadatas", "distances"],
    )

    hits = []
    for text, metadata, distance in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        hits.append({
            "text": text,
            "source": _infer_source(metadata),
            "score": round(1 - distance, 4),
            "metadata": metadata,
        })

    return hits


def _infer_source(metadata):
    if metadata.get("source"):
        return metadata["source"]
    if metadata.get("category_id"):
        return "owasp"
    if metadata.get("family"):
        return "nist_800_53"
    return "mitre_attack"
