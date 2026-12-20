from src.ingestion.loader import load_uploaded_documents

from src.chunking.chunker import chunk_documents

from src.embeddings.embedder import generate_embeddings

from src.vectordb.vector_store import (
    create_session_vector_store,
    store_embeddings
)

def process_documents(uploaded_files, model):

    documents = load_uploaded_documents(uploaded_files)

    if not documents:
        raise ValueError("No documents found.")

    readable_files = {
        document["source"]
        for document in documents
        if document["text"].strip()
    }

    unreadable_files = [
        file.name
        for file in uploaded_files
        if file.name not in readable_files
    ]

    if unreadable_files:
        raise ValueError(
            "No readable text found in: "
            + ", ".join(unreadable_files)
            + ". Please upload text-based documents."
    )

    chunks = chunk_documents(
        documents,
        chunk_size=100,
        overlap=20
    )

    if not chunks:
        raise ValueError("No readable text found.")

    embeddings = generate_embeddings(chunks, model)

    client, collection = create_session_vector_store()

    batch_size = 100

    try:
        for start in range(0, len(chunks), batch_size):
            end = start + batch_size

            store_embeddings(
                collection,
                chunks[start:end],
                embeddings[start:end]
            )

        if collection.count() != len(chunks):
            raise RuntimeError("Incomplete indexing.")

    except Exception:
        client.delete_collection(name=collection.name)
        raise

    return {
        "client": client,
        "collection": collection,
        "total_files": len(uploaded_files),
        "total_records": len(documents),
        "total_chunks": len(chunks)
    }