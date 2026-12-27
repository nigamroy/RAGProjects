from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from pypdf import PdfReader
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings

def build_index():
    project_dir = Path(__file__).parent
    index_dir = project_dir / "vector_store"
    load_dotenv(project_dir/".env")

    if index_dir.exists():
        raise FileExistsError(
            "vector_store already exists. "
            "Reopen the existing index instead of rebuilding it."
        )

    pages = load_pdf_pages(project_dir / "pdfs")
    chunks = split_pdf_pages(pages)

    if not chunks:
        raise ValueError("No chunks available to index.")

    embeddings = GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-2-preview",
        output_dimensionality=768,
    )

    vector_store = Chroma(
        collection_name="study_notes",
        embedding_function=embeddings,
        persist_directory=str(index_dir),
    )

    chunk_ids = [chunk.metadata["chunk_id"] for chunk in chunks]

    saved_ids = vector_store.add_documents(
        documents=chunks,
        ids=chunk_ids,
    )

    print(f"Loaded {len(pages)} pages.")
    print(f"Saved {len(saved_ids)} chunks.")
    print(f"Index location: {index_dir}")


def load_pdf_pages(pdf_dir: Path) -> list[Document]:
    # Stop early if the supplied folder does not exist.
    if not pdf_dir.is_dir():
        raise FileNotFoundError(f"Directory not found: {pdf_dir}")

    # Find PDF files, including extensions such as .PDF.
    # Sort them so loading order is consistent.
    files = sorted(
        path for path in pdf_dir.iterdir()
        if path.is_file() and path.suffix.lower() == ".pdf"
    )

    if not files:
        raise ValueError("No PDF files found.")

    documents = []

    for file_path in files:
        reader = PdfReader(str(file_path))

        # This version does not handle password-protected PDFs.
        if reader.is_encrypted:
            raise ValueError(
                f"Encrypted PDFs are not supported: {file_path.name}"
            )

        # Number pages from 1 to match physical PDF page positions.
        for page_number, page in enumerate(reader.pages, start=1):
            # Convert missing extraction results to an empty string.
            text = (page.extract_text() or "").strip()

            # Skip empty pages while preserving original page numbering.
            if not text:
                print(
                    f"Skipping page with no extracted text: "
                    f"{file_path.name}, page {page_number}"
                )
                continue

            # Store text with the metadata needed for future citations.
            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": file_path.name,
                        "page_number": page_number,
                    },
                )
            )

    # Files may exist while none contain extractable text.
    if not documents:
        raise ValueError("No text could be extracted from the PDFs.")

    return documents


def split_pdf_pages(pages: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=700,
        chunk_overlap = 100,
        length_function=len,
        add_start_index=True,
    )

    chunks = splitter.split_documents(pages)
    for chunk in chunks:
        source = chunk.metadata["source"]
        page_number = chunk.metadata["page_number"]
        start_index = chunk.metadata["start_index"]

        chunk.metadata["chunk_id"] = (
            f"{source}:p{page_number}:c{start_index}"
        )

    return chunks


if __name__ == "__main__":
    try:
        build_index()
    except Exception as error:
        print(f"Index creation failed: {error}")