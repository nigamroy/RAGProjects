
from pathlib import Path

from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings


def open_index() -> Chroma:
    index_dir = Path(__file__).parent / "vector_store"

    # Require an existing index directory.
    if not index_dir.is_dir():
        raise FileNotFoundError(
            "No vector_store folder found. Run python ingest.py first."
        )

    # Match the settings used when creating document embeddings.
    embeddings = GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-2-preview",
        output_dimensionality=768,
    )

    # Open the existing collection; do not silently create a new one.
    return Chroma(
        collection_name="study_notes",
        embedding_function=embeddings,
        persist_directory=str(index_dir),
        create_collection_if_not_exists=False,
    )


def search_notes(
    vector_store: Chroma,
    question: str,
    source: str | None = None
):
    if source is None:
        return vector_store.similarity_search(question,k = 3)

    return vector_store.similarity_search(question,filter={'source':source},k=3)
        