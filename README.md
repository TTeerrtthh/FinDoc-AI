# FinDoc AI

Ask questions about annual reports and financial policies, then check the answer against the source page.

[Open the Streamlit app](https://fin-doc-ai.streamlit.app/) · [Source code](https://github.com/TTeerrtthh/FinDoc-AI)

## Try it in a minute

Save the following fictional policy as `refunds.txt`, upload it and choose **Process Documents**.

> Merchant refunds are processed within five business days. This policy contains no individual transaction records.

| Ask | What to check |
| --- | --- |
| How many business days does a merchant refund take? | The answer should say five business days. Expand the sources and verify page 1. |
| Has refund R-104 been paid? | The document has no transaction records. A grounded answer should acknowledge that gap. |

Use only public or synthetic data. The app processes uploads on the server and sends the question and selected excerpts to Google Gemini for answer generation.

## What happens behind the scenes

1. **Read** — pypdf extracts text from each PDF page. A TXT file becomes one record. Each record retains its filename and page number.
2. **Split** — Each passage contains up to 100 words. Consecutive passages on a page share 20 words to preserve context.
3. **Index** — Sentence Transformers converts passages into 384-dimensional vectors with all-MiniLM-L6-v2. ChromaDB stores the vectors, text and source metadata.
4. **Retrieve** — The same model embeds the question. Chroma ranks passages by cosine similarity and returns up to five by default.
5. **Answer** — Gemini receives the question, selected passages and citation instructions. The reader can expand the passages and verify the answer.

The Streamlit app caches the embedding model and creates a separate in-memory collection per document set. The command-line workflow uses a persistent local collection.

## Example run

A local run on a 143-page Jio Financial Services annual report produced 1,722 searchable passages in 41.62 seconds. This was one indexing run on a personal computer. It does not measure answer accuracy or cloud latency.

## Run locally

Use Python 3.12 and PowerShell from the project directory.

```powershell
git clone https://github.com/TTeerrtthh/FinDoc-AI.git
cd FinDoc-AI
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Set `GEMINI_API_KEY` and `GEMINI_MODEL` in the private .env file. Choose a Gemini model available to your account. Keep .env out of Git.

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The first use of semantic search needs internet access to download MiniLM. For terminal use, place documents under `data/documents/`, run `python build_index.py` and then `python main.py` in the activated environment.

## Deployment

Streamlit Community Cloud runs app.py and the Python backend from the main branch. Set GEMINI_API_KEY and GEMINI_MODEL as top-level values in the app's Secrets settings. Never commit the secret values. Public AI queries can consume the owner's API quota.

## Limits

- Scanned PDFs need OCR. Financial tables may lose column alignment during extraction.
- Retrieved passages can be unrelated. Similarity is a ranking signal, and every cited number should be checked against the original report.
- Page references use physical PDF pages. Printed page labels may differ.
- Chat history is displayed within a session. Each question is answered independently.
- This application cannot look up live transactions or provide personalised financial advice.
