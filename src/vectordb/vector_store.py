import chromadb
from uuid import uuid4

def get_vector_store():

    client = chromadb.PersistentClient(
        path = "data/vector_store"
    )

    collection = client.get_or_create_collection(
        name ="financial_documents",
        embedding_function = None,
        configuration = {
            "hnsw" : {
                "space" : "cosine",
            }
        }
    )

    return collection

def store_embeddings(collections, chunks, embeddings):

    if len(chunks) != len(embeddings):
        raise ValueError("Chunks and embeddings do not match")

    ids = []
    documents = []
    metadatas = []

    for chunk in chunks:
        ids.append(f"chunk_{chunk['chunk_id']}")

        documents.append(chunk["text"])

        metadata = {
            "source": chunk["source"],
            "page": chunk["page"],
            "chunk_id": chunk["chunk_id"]
        }

        metadatas.append(metadata)

    collections.upsert(
        ids = ids,
        documents = documents,
        metadatas = metadatas,
        embeddings = embeddings.tolist()
    )

def create_session_vector_store():
    client = chromadb.EphemeralClient()

    collection_name = f"session_{uuid4().hex}"

    collection = client.create_collection(
        name=collection_name,
        embedding_function=None,
        configuration={
            "hnsw": {
                "space": "cosine"
            }
        }
    )

    return client, collection