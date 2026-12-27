from pathlib import Path

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser

from prompt import prompt
from retrieval import open_index, search_notes


def main():
    # Load the API key from this project's .env file.
    load_dotenv(Path(__file__).parent / ".env")

    try:
        # Reopen saved embeddings without re-indexing the PDFs.
        vector_store = open_index()

        # Configure the model that will answer using retrieved passages.
        model = ChatGoogleGenerativeAI(
            model="gemini-3.5-flash-lite"
        )
        answer_chain = prompt | model | StrOutputParser()

        # List sources actually present in the saved index.
        records = vector_store.get(include=["metadatas"])
        sources = sorted({
            metadata["source"]
            for metadata in records["metadatas"]
        })

    except Exception as error:
        print(f"Setup failed: {error}")
        return

    if not sources:
        print("The index is empty. Build it before searching.")
        return

    print("Indexed PDFs:")
    for source in sources:
        print("-", source)

    print("\nType 'exit' at the question prompt to quit.")

    while True:
        question = input("\nQuestion: ").strip()

        if question.lower() == "exit":
            print("Goodbye!")
            break

        # Avoid API requests for empty questions.
        if not question:
            print("Please enter a question.")
            continue

        selected_source = input(
            "PDF filename, 'all', or Enter to search all: "
        ).strip()

        # An empty string means no source restriction.
        if selected_source.lower() == "all":
            selected_source = ""

        if selected_source and selected_source not in sources:
            print("Unknown filename. Choose one from the list above.")
            continue

        try:
            # Retrieve evidence before generating an answer.
            documents = search_notes(
                vector_store,
                question,
                source=selected_source or None,
            )
        except Exception as error:
            print(f"Search failed: {error}")
            continue

        if not documents:
            print("No passages returned.")
            continue

        # Labels apply only to this question's retrieved passages.
        context = "\n\n".join(
            f"[S{index}]\n{document.page_content}"
            for index, document in enumerate(documents, start=1)
        )

        try:
            # The prompt instructs Gemini to answer from the evidence
            # and acknowledge when the information is missing.
            answer = answer_chain.invoke({
                "context": context,
                "question": question,
            })
        except Exception as error:
            print(f"Answer generation failed: {error}")
            continue

        print("\nAnswer:", answer)

        # Use stored metadata for filenames and physical PDF page numbers.
        print("\nRetrieved sources:")
        for index, document in enumerate(documents, start=1):
            print(
                f"[S{index}] {document.metadata['source']} "
                f"— PDF page {document.metadata['page_number']}"
            )


if __name__ == "__main__":
    main()