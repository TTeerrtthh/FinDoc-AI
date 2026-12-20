def split_text(text, chunk_size = 100, overlap = 20):
    if not 0 <= overlap < chunk_size:
        raise ValueError("Invalid chunk size or overlap")

    words = text.split()

    chunks = []

    step = chunk_size - overlap

    for start in range(0, len(words), step):
        end = start + chunk_size

        chunk = words[start:end]

        chunk_text = " ".join(chunk)

        chunks.append(chunk_text)

        if end >= len(words):
            break

    return chunks


def chunk_documents(documents, chunk_size=100, overlap=20):
    all_chunks = []

    for document in documents:
        chunks = split_text(
            document["text"],
            chunk_size,
            overlap
        )

        for chunk in chunks:
            chunk_data = {
                "chunk_id": len(all_chunks) + 1,
                "source": document["source"],
                "page": document["page"],
                "text": chunk
            }

            all_chunks.append(chunk_data)

    return all_chunks