from src.retrieval.retriever import retrieve_chunks
from src.prompts.prompt_templates import build_prompt
from src.llm.llm_client import generate_answer


def rag_pipeline(
    question,
    model,
    collection,
    client,
    top_k=5
):

    retrieved_chunks = retrieve_chunks(
        question,
        model,
        collection,
        top_k
    )

    if not retrieved_chunks:
        return {
            "answer": "No relevant documents found.",
            "sources": []
        }

    prompt = build_prompt(
        question,
        retrieved_chunks
    )

    answer = generate_answer(
        client,
        prompt
    )

    return {
        "answer": answer,
        "sources": retrieved_chunks
    }