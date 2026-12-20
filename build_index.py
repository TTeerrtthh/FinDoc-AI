from src.ingestion.loader import load_documents
from src.chunking.chunker import chunk_documents

from src.embeddings.embedder import (
    load_embedding_model,
    generate_embeddings
)

from src.vectordb.vector_store import (
    get_vector_store,
    store_embeddings
)

print("Loading documents...")

documents = load_documents("data/documents")

print("Creating chunks...")

chunks = chunk_documents(
    documents,
    chunk_size = 100,
    overlap = 20
)

if not chunks:
    raise ValueError("No text chunks were generated")

print("Loading embedding model...")

model = load_embedding_model()

print("Generating embeddings...")

embeddings = generate_embeddings(chunks, model)

print("Connecting to ChromaDB...")

collection = get_vector_store()

print("Storing embeddings in ChromaDB...")

batch_size = 100

for start in range(0, len(chunks), batch_size):
    end = start + batch_size

    store_embeddings(
        collection,
        chunks[start:end],
        embeddings[start:end]
    )

print("Indexing completed successfully")

print("Document records:", len(documents))
print("Total chunks:", len(chunks))
print("Embedding shape:", embeddings.shape)
print("Stored records:", collection.count())

