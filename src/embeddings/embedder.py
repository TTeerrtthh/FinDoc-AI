from sentence_transformers import SentenceTransformer

def load_embedding_model():
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")

    return model

def generate_embeddings(chunks, model):
    texts = []

    for chunk in chunks:
        texts.append(chunk["text"])

    embeddings = model.encode(
        texts,
        batch_size = 20,
        show_progress_bar = True,
        normalize_embeddings = True
    )

    return embeddings