from src.embeddings.embedder import load_embedding_model
from src.vectordb.vector_store import get_vector_store
from src.llm.llm_client import get_llm_client
from src.pipeline import rag_pipeline
from google.genai import errors

print("Loading FinDoc AI...")

model = load_embedding_model()

collection = get_vector_store()

client = get_llm_client()


print("Total stored chunks:", collection.count())

print("FinDoc AI is ready!")


while True:

    question = input("\nEnter your question: ").strip()

    if question.lower() == "exit":
        break

    if not question:
        print("Please enter a question.")
        continue

    try:

        result = rag_pipeline(
            question,
            model,
            collection,
            client
        )

        print("\nANSWER")
        print(result["answer"])

        print("\nRETRIEVED SOURCES")

        for i, source in enumerate(
            result["sources"], start=1
        ):

            print(
                f"[{i}] {source['source']} "
                f"- Page {source['page']}"
            )

        print("-" * 150)

    except errors.ServerError as error:
        print("\nGemini server error")
        print("Status code:", error.code)
        print("Please try again shortly.")

    except errors.ClientError as error:
        print("\nGemini client error")
        print("Status code:", error.code)

        if error.code == 429:
            print("Rate limit or quota exceeded.")

        elif error.code == 403:
            print("Check API key permissions.")

        elif error.code == 404:
            print("Check your Gemini model name.")

        else:
            print("Check your API request configuration.")

    except Exception as error:
        print("\nUnexpected error:", type(error).__name__)