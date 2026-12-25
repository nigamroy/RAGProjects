from pathlib import Path
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_google_genai import GoogleGenerativeAIEmbeddings

def build_vector_store(chunks: list[Document]) -> InMemoryVectorStore:
    if not chunks:
        raise ValueError("No chunks found")

    embedding = GoogleGenerativeAIEmbeddings(model="gemini-embedding-2-preview",
        output_dimensionality=768,
    )

    vector_store = InMemoryVectorStore(embedding = embedding)

    ids = vector_store.add_documents(chunks)
    print(f"Indexed {len(ids)} chunks.")

    return vector_store

def split_notes(documents: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size = 1000,
        chunk_overlap = 100,
        length_function = len,
        add_start_index = True,
    )

    chunks = splitter.split_documents(documents)

    for index, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = f"chunk_{index}"

    return chunks


def load_notes(notes_dir: Path) -> list[Document]:
    if not notes_dir.is_dir():
        raise FileNotFoundError(f"Directory not found: {notes_dir}")

    files = sorted(notes_dir.glob("*.txt"))

    if not files:
        raise ValueError("No .txt files found in directory ")

    documents = []

    for file_path in files:
        text = file_path.read_text(encoding = "utf-8").strip()
        
        if not text:
            raise ValueError(f"Notes file is empty:{file_path.name}")

        document = Document(
            page_content=text,
            metadata={"source": file_path.name}
        )

        documents.append(document)

    return documents




