import time

import streamlit as st
from google.genai import errors

from src.document_processor import process_documents
from src.embeddings.embedder import load_embedding_model
from src.llm.llm_client import get_llm_client
from src.pipeline import rag_pipeline


# --------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------

st.set_page_config(
    page_title="FinDoc AI",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# --------------------------------------------
# 2. LOAD AND CACHE EMBEDDING MODEL
# --------------------------------------------

@st.cache_resource
def get_embedding_model():
    return load_embedding_model()


# --------------------------------------------
# 3. MANAGE SESSION VECTOR STORE
# --------------------------------------------

def release_index(index):
    index["client"].delete_collection(
        name=index["collection"].name
    )


@st.cache_resource(
    scope="session",
    on_release=release_index,
    show_spinner=False
)
def build_user_index(_uploaded_files):

    model = get_embedding_model()

    return process_documents(
        _uploaded_files,
        model
    )


# --------------------------------------------
# 4. INITIALISE SESSION STATE
# --------------------------------------------

if "index" not in st.session_state:
    st.session_state.index = None

if "messages" not in st.session_state:
    st.session_state.messages = []

if "processing_time" not in st.session_state:
    st.session_state.processing_time = 0

if "llm_client" not in st.session_state:
    st.session_state.llm_client = None


# --------------------------------------------
# 5. RESET DOCUMENTS
# --------------------------------------------

def reset_documents():

    st.session_state.index = None
    st.session_state.messages = []
    st.session_state.processing_time = 0

    build_user_index.clear()


# --------------------------------------------
# 6. CLEAR CHAT HISTORY
# --------------------------------------------

def clear_chat():

    st.session_state.messages = []


# --------------------------------------------
# 7. FORMAT FILE SIZE
# --------------------------------------------

def format_file_size(size):

    if size < 1024:
        return f"{size} B"

    elif size < 1024 * 1024:
        return f"{size / 1024:.2f} KB"

    else:
        return f"{size / (1024 * 1024):.2f} MB"


# --------------------------------------------
# 8. DISPLAY RETRIEVED SOURCES
# --------------------------------------------

def display_sources(sources):

    if not sources:
        return

    with st.expander(
        f"📚 Retrieved Sources ({len(sources)})"
    ):

        for i, source in enumerate(sources, start=1):

            st.markdown(
                f"**[{i}] {source['source']}**"
            )

            st.caption(
                f"Page {source['page']}"
            )

            if "similarity_score" in source:

                st.caption(
                    f"Similarity score: "
                    f"{source['similarity_score']:.4f}"
                )

            st.text(source["text"])

            st.divider()


# --------------------------------------------
# 9. DISPLAY CHAT MESSAGE
# --------------------------------------------

def display_message(message):

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message["role"] == "assistant":

            if "response_time" in message:

                st.caption(
                    f"⏱ Response time: "
                    f"{message['response_time']:.2f} seconds"
                )

            if "sources" in message:

                display_sources(message["sources"])


# --------------------------------------------
# 10. APPLICATION HEADER
# --------------------------------------------

st.title("📊 FinDoc AI")

st.caption(
    "AI-powered financial document analysis "
    "and question answering"
)

st.divider()


# --------------------------------------------
# 11. SIDEBAR
# --------------------------------------------

with st.sidebar:

    st.header("📁 Document Manager")

    uploaded_files = st.file_uploader(
        "Upload financial documents",
        type=["pdf", "txt"],
        accept_multiple_files=True,
        on_change=reset_documents,
        key="document_uploader"
    )

    process_button = st.button(
        "Process Documents",
        type="primary",
        width="stretch",
        disabled=not uploaded_files
    )

    if uploaded_files:

        st.success(
            f"{len(uploaded_files)} document(s) selected"
        )

        for file in uploaded_files:

            st.write(f"📄 {file.name}")

            st.caption(
                format_file_size(file.size)
            )

    st.divider()

    st.subheader("⚙️ Chat Settings")

    top_k = st.slider(
        "Number of retrieved chunks",
        min_value=1,
        max_value=10,
        value=5,
        step=1
    )

    st.button(
        "Clear Chat",
        on_click=clear_chat,
        width="stretch"
    )

    st.divider()

    st.subheader("About FinDoc AI")

    st.caption(
        "FinDoc AI uses Retrieval-Augmented "
        "Generation (RAG) to answer questions "
        "from uploaded financial documents."
    )

    st.caption(
        "Your questions and retrieved document "
        "excerpts are sent to Google Gemini. "
        "Avoid uploading confidential information."
    )


# --------------------------------------------
# 12. DOCUMENT PROCESSING
# --------------------------------------------

if process_button:

    if not uploaded_files:

        st.warning(
            "Please upload at least one document."
        )

    elif st.session_state.index is not None:

        st.info(
            "These documents are already processed."
        )

    else:

        try:

            start_time = time.perf_counter()

            with st.spinner(
                "Extracting text, creating chunks "
                "and generating embeddings..."
            ):

                st.session_state.index = (
                    build_user_index(uploaded_files)
                )

            end_time = time.perf_counter()

            st.session_state.processing_time = (
                end_time - start_time
            )

        except ValueError as error:

            st.error(str(error))

        except Exception as error:

            st.error(
                f"Document processing failed: "
                f"{type(error).__name__}"
            )


# --------------------------------------------
# 13. DOCUMENT ANALYTICS
# --------------------------------------------

if st.session_state.index is not None:

    index = st.session_state.index

    st.success(
        "Documents processed successfully. "
        "Your knowledge base is ready!"
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Documents",
        index["total_files"]
    )

    col2.metric(
        "Document Records",
        index["total_records"]
    )

    col3.metric(
        "Searchable Chunks",
        index["total_chunks"]
    )

    col4.metric(
        "Processing Time",
        f"{st.session_state.processing_time:.2f}s"
    )

    st.divider()

else:

    st.info(
        "Upload and process financial documents "
        "using the sidebar to begin."
    )


# --------------------------------------------
# 14. CHAT INTERFACE
# --------------------------------------------

st.subheader("💬 Ask your documents")

if (
    st.session_state.index is not None
    and not st.session_state.messages
):

    st.caption(
        "Ask questions about financial performance, "
        "business segments, policies or other "
        "information available in your documents."
    )


# --------------------------------------------
# 15. DISPLAY PREVIOUS MESSAGES
# --------------------------------------------

for message in st.session_state.messages:

    display_message(message)


# --------------------------------------------
# 16. ACCEPT USER QUESTION
# --------------------------------------------

question = st.chat_input(
    "Ask a question about your financial documents...",
    disabled=st.session_state.index is None
)


# --------------------------------------------
# 17. GENERATE AI ANSWER
# --------------------------------------------

if question and question.strip():

    question = question.strip()

    user_message = {
        "role": "user",
        "content": question
    }

    st.session_state.messages.append(user_message)

    display_message(user_message)

    try:

        start_time = time.perf_counter()

        with st.spinner(
            "Searching documents and generating an answer..."
        ):

            model = get_embedding_model()

            collection = (
                st.session_state.index["collection"]
            )

            if st.session_state.llm_client is None:

                st.session_state.llm_client = (
                    get_llm_client()
                )

            client = st.session_state.llm_client

            result = rag_pipeline(
                question,
                model,
                collection,
                client,
                top_k=top_k
            )

        end_time = time.perf_counter()

        response_time = end_time - start_time

        assistant_message = {
            "role": "assistant",
            "content": result["answer"],
            "sources": result["sources"],
            "response_time": response_time
        }

        st.session_state.messages.append(
            assistant_message
        )

        display_message(assistant_message)


    # ----------------------------------------
    # 18. API ERROR HANDLING
    # ----------------------------------------

    except errors.ServerError as error:

        st.error(
            f"Gemini service is temporarily unavailable "
            f"(Error {error.code}). "
            "Please try again after a short wait."
        )

    except errors.ClientError as error:

        if error.code == 429:

            st.warning(
                "API rate limit or quota exceeded. "
                "Please check your Gemini API usage."
            )

        elif error.code == 403:

            st.error(
                "API access denied. "
                "Check your API key and permissions."
            )

        elif error.code == 404:

            st.error(
                "The configured Gemini model "
                "could not be found."
            )

        else:

            st.error(
                f"Gemini API error: {error.code}"
            )

    except Exception as error:

        st.error(
            f"Unable to generate an answer. "
            f"Error type: {type(error).__name__}"
        )


# --------------------------------------------
# 19. DISCLAIMER
# --------------------------------------------

st.divider()

st.caption(
    "FinDoc AI may generate inaccurate responses. "
    "Verify important financial information against "
    "the original documents. "
    "This application does not provide investment advice."
)