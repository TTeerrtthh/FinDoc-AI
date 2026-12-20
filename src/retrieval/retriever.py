def retrieve_chunks(question, model, collection, top_k=5):

    if not question.strip():
        raise ValueError("Question cannot be empty")

    if top_k < 1:
        raise ValueError("top_k must be positive")

    total_records = collection.count()

    if total_records == 0:
        return []

    query_embedding = model.encode(
        [question],
        normalize_embeddings=True
    )

    results = collection.query(
        query_embeddings=query_embedding.tolist(),
        n_results=min(top_k, total_records),
        include=["documents", "metadatas", "distances"]
    )

    retrieved_chunks = []
    
    for i in range(len(results["documents"][0])):

        chunk = {
            "text": results["documents"][0][i],
            "source": results["metadatas"][0][i]["source"],
            "page": results["metadatas"][0][i]["page"],
            "chunk_id": results["metadatas"][0][i]["chunk_id"],
            "similarity_score": 1 - results["distances"][0][i]
        }

        retrieved_chunks.append(chunk)

    return retrieved_chunks