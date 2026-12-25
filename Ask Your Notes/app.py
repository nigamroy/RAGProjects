from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_google_genai import ChatGoogleGenerativeAI

from ingest import build_vector_store, load_notes, split_notes
from prompt import prompt

PROJECT_DIR = Path(__file__).parent
NOTES_DIR = PROJECT_DIR / "notes"
MODEL_NAME = "gemini-3.5-flash-lite"

SAMPLE_QUESTIONS = [
    "Why was XGBoost selected?",
    "What happens with a batch of 150 units?",
    "What happens if more than three telemetry features are missing?",
    "What defines a positive target label?",
    "What is the annual budget?",
    "What is the batch limit and annual budget?",
]

load_dotenv(PROJECT_DIR / ".env")

st.set_page_config(
    page_title="Ask Your Notes",
    page_icon="📝",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Indexing notes with Gemini embeddings...")
def init_rag_pipeline():
    documents = load_notes(NOTES_DIR)
    chunks = split_notes(documents)
    vector_store = build_vector_store(chunks)
    model = ChatGoogleGenerativeAI(model=MODEL_NAME)
    answer_chain = prompt | model | StrOutputParser()
    return documents, chunks, vector_store, answer_chain


def run_query(question: str, vector_store, answer_chain, top_k: int) -> dict:
    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": top_k},
    )
    retrieved_docs = retriever.invoke(question)

    if not retrieved_docs:
        return {
            "answer": "No passages were retrieved from your notes.",
            "sources": [],
        }

    context = "\n\n".join(
        f"[S{index}]\n{doc.page_content}"
        for index, doc in enumerate(retrieved_docs, start=1)
    )
    answer = answer_chain.invoke({"context": context, "question": question})

    sources = [
        {
            "label": f"S{index}",
            "source": doc.metadata.get("source", "unknown"),
            "chunk_id": doc.metadata.get("chunk_id", f"chunk_{index - 1}"),
            "content": doc.page_content,
        }
        for index, doc in enumerate(retrieved_docs, start=1)
    ]
    return {"answer": answer, "sources": sources}


def render_sources(sources: list[dict], show_passages: bool):
    if not sources:
        return

    badges = "  ·  ".join(
        f"`[{s['label']}]` {s['source']} — `{s['chunk_id']}`" for s in sources
    )
    st.caption(f"**Sources:** {badges}")

    if show_passages:
        with st.expander(f"View retrieved passages ({len(sources)})", expanded=False):
            for s in sources:
                st.markdown(f"**[{s['label']}] {s['source']}** (`{s['chunk_id']}`)")
                st.code(s["content"], language="text")


def main():
    # Minimal polish for spacing and readable chat typography
    st.markdown(
        """
        <style>
        .block-container { padding-top: 2rem; max-width: 960px; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "pending_question" not in st.session_state:
        st.session_state.pending_question = None

    # Initialize RAG pipeline
    try:
        documents, chunks, vector_store, answer_chain = init_rag_pipeline()
    except Exception as error:
        st.error(f"Failed to initialize the RAG pipeline: {error}")
        st.info(
            "Check that `.env` contains a valid API key and that `notes/` has non-empty `.txt` files."
        )
        return

    # Sidebar controls and index status
    with st.sidebar:
        st.title("📝 Ask Your Notes")
        st.caption(f"Model: `{MODEL_NAME}`")

        st.divider()
        st.subheader("Retrieval Settings")
        top_k = st.slider(
            "Top-k retrieved chunks",
            min_value=1,
            max_value=max(1, len(chunks)),
            value=min(2, len(chunks)),
        )
        show_passages = st.toggle("Show retrieved passages", value=True)

        st.divider()
        st.subheader(f"Indexed Notes ({len(documents)})")
        st.caption(f"{len(chunks)} total chunks in memory")
        for doc in documents:
            name = doc.metadata.get("source", "unknown")
            char_count = len(doc.page_content)
            st.markdown(f"- `{name}` ({char_count:,} chars)")

        col1, col2 = st.columns(2)
        with col1:
            if st.button("Rebuild index", use_container_width=True):
                init_rag_pipeline.clear()
                st.rerun()
        with col2:
            if st.button("Clear chat", use_container_width=True):
                st.session_state.messages = []
                st.rerun()

        st.divider()
        st.subheader("Try a question")
        for q in SAMPLE_QUESTIONS:
            if st.button(q, use_container_width=True, key=f"sample_{q}"):
                st.session_state.pending_question = q
                st.rerun()

    # Main header
    st.title("Ask Your Notes")
    st.caption(
        "Answers are strictly grounded in your local `.txt` notes with inline passage citations."
    )

    # Empty state hint
    if not st.session_state.messages:
        st.info(
            "Ask a question below or pick a sample question from the sidebar to get started."
        )

    # Render conversation history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                render_sources(message.get("sources", []), show_passages)

    # Accept input from chat box or sidebar sample button
    user_question = st.chat_input("Ask a question about your notes...")
    if not user_question and st.session_state.pending_question:
        user_question = st.session_state.pending_question
        st.session_state.pending_question = None

    if user_question:
        st.session_state.messages.append({"role": "user", "content": user_question})
        with st.chat_message("user"):
            st.markdown(user_question)

        with st.chat_message("assistant"):
            with st.spinner("Searching notes and generating answer..."):
                try:
                    result = run_query(user_question, vector_store, answer_chain, top_k)
                    answer = result["answer"]
                    sources = result["sources"]
                except Exception as error:
                    answer = f"Error generating answer: {error}"
                    sources = []

            st.markdown(answer)
            render_sources(sources, show_passages)

        st.session_state.messages.append(
            {"role": "assistant", "content": answer, "sources": sources}
        )


if __name__ == "__main__":
    main()
