from pathlib import Path

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser

from ingest import load_notes, split_notes, build_vector_store
from prompt import prompt


SHOW_RETRIEVED_TEXT = False


def main():
    project_dir = Path(__file__).parent
    load_dotenv(project_dir / ".env")

    try:
        documents = load_notes(project_dir / "notes")
        chunks = split_notes(documents)

        print(f"Loaded {len(documents)} documents.")
        print(f"Created {len(chunks)} chunks.")

        vector_store = build_vector_store(chunks)

        retriever = vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 2},
        )

        model = ChatGoogleGenerativeAI(
            model="gemini-3.5-flash-lite"
        )

        answer_chain = prompt | model | StrOutputParser()

    except Exception as error:
        print(f"Setup failed: {error}")
        return

    print("Ready! Type 'exit' to quit.")

    while True:
        question = input("\nAsk your notes: ").strip()

        if question.lower() == "exit":
            print("Goodbye!")
            break

        if not question:
            print("Please enter a question.")
            continue

        # 1. Retrieve passages for the current question.
        try:
            retrieved_docs = retriever.invoke(question)
        except Exception as error:
            print(f"Retrieval failed: {error}")
            continue

        # 2. Skip generation if no passages were returned.
        if not retrieved_docs:
            print("\nAnswer: No passages were retrieved.")
            continue

        # 3. Optionally display the retrieved evidence for inspection.
        if SHOW_RETRIEVED_TEXT:
            for rank, document in enumerate(retrieved_docs, start=1):
                print(f"\nMatch {rank}")
                print("Source:", document.metadata["source"])
                print("Chunk:", document.metadata["chunk_id"])
                print(document.page_content)

        # 4. Label the passages so the model can cite them.
        context = "\n\n".join(
            f"[S{index}]\n{document.page_content}"
            for index, document in enumerate(retrieved_docs, start=1)
        )

        # 5. Generate an answer from the retrieved evidence.
        try:
            answer = answer_chain.invoke({
                "context": context,
                "question": question,
            })
        except Exception as error:
            print(f"Answer generation failed: {error}")
            continue

        print("\nAnswer:", answer)

        # 6. Map each label to its original source.
        print("\nRetrieved sources:")
        for index, document in enumerate(retrieved_docs, start=1):
            print(
                f"[S{index}] {document.metadata['source']} "
                f"— {document.metadata['chunk_id']}"
            )


if __name__ == "__main__":
    main()