import os

from dotenv import load_dotenv
from google import genai
from google.genai import types


load_dotenv()


def get_llm_client():

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError("Gemini API key is missing")

    retry_options = types.HttpRetryOptions(
        attempts=3,
        initial_delay=2,
        exp_base=2,
        max_delay=15,
        http_status_codes=[500, 502, 503, 504]
    )

    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            retry_options=retry_options
        )
    )

    return client


def generate_answer(client, prompt):

    model_name = os.getenv("GEMINI_MODEL")

    if not model_name:
        raise ValueError("Gemini model is missing")

    response = client.models.generate_content(
        model=model_name,
        contents=prompt
    )

    return response.text or "No answer was generated."