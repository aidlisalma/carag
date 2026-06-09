def chunk_text(text, max_chars=1500, overlap=150):
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]

    chunks = []
    current = ""

    for para in paragraphs:
        if len(current) + len(para) + 2 <= max_chars:
            current = current + "\n\n" + para if current else para
        else:
            if current:
                chunks.append(current)
            if len(para) > max_chars:
                for i in range(0, len(para), max_chars - overlap):
                    chunks.append(para[i:i + max_chars])
            else:
                current = para

    if current:
        chunks.append(current)

    return chunks


def chunk_document(doc, max_chars=1500, overlap=150):
    chunks = chunk_text(doc["text"], max_chars=max_chars, overlap=overlap)

    result = []
    for i, chunk in enumerate(chunks):
        result.append({
            "id": f"{doc['id']}_{i}",
            "text": chunk,
            "source": doc["source"],
            "metadata": {
                **doc["metadata"],
                "source": doc["source"],
                "original_id": doc["id"],
                "chunk_index": i,
                "total_chunks": len(chunks),
            }
        })

    return result
