import chromadb
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from src.config import CHROMA_DIR, EMBED_MODEL
from src.ingestion.parsers import parse_mitre, parse_owasp, parse_nist
from src.ingestion.chunker import chunk_document

COLLECTION_NAME = "carag"
BATCH_SIZE = 64


def get_collection():
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def index_chunks(chunks, collection, model):
    for i in tqdm(range(0, len(chunks), BATCH_SIZE), desc="Indexing"):
        batch = chunks[i : i + BATCH_SIZE]

        ids = [c["id"] for c in batch]
        texts = [c["text"] for c in batch]
        metadatas = [
            {k: v for k, v in c["metadata"].items() if isinstance(v, (str, int, float, bool))}
            for c in batch
        ]

        embeddings = model.encode(texts, normalize_embeddings=True).tolist()

        collection.upsert(ids=ids, documents=texts, embeddings=embeddings, metadatas=metadatas)


def run():
    print(f"Loading embedding model: {EMBED_MODEL}")
    model = SentenceTransformer(EMBED_MODEL)

    print("Parsing sources...")
    docs = parse_mitre() + parse_owasp() + parse_nist()
    print(f"  {len(docs)} documents parsed")

    chunks = [chunk for doc in docs for chunk in chunk_document(doc)]
    print(f"  {len(chunks)} chunks after splitting")

    collection = get_collection()
    index_chunks(chunks, collection, model)

    print(f"\nDone. {collection.count()} chunks in ChromaDB.")


if __name__ == "__main__":
    run()
