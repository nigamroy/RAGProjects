# Ask Your Notes

A terminal RAG application that answers questions using local text notes.

## Features

- Loads text files with source metadata
- Splits documents into overlapping chunks
- Creates embeddings using Google's embedding API
- Retrieves relevant chunks from an in-memory vector store
- Generates answers using Gemini
- Displays source labels and filenames
- Instructs the model to acknowledge insufficient evidence

## Setup

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Create `.env` containing:

```dotenv
GOOGLE_API_KEY=your_api_key_here
```

Keep `.env` excluded from Git. Place UTF-8 `.txt` files in `notes/`.

## Run

### CLI

```bash
python main.py
```

Ask questions about your notes. Type `exit` to quit.

### Streamlit UI

```bash
streamlit run app.py
```

Includes a cached vector index, adjustable `top-k` slider, passage inspection toggle, sidebar note list, one-click sample questions, and chat history.

## Workflow

Indexing:
Load notes → split into chunks → embed chunks → store vectors.

Question answering:
Embed question → retrieve chunks → construct context → generate answer.

## Current Settings

- Chunk size: 1,000 characters
- Target overlap: 100 characters
- Embedding dimensions: 768
- Retrieved chunks per question: 2
- Vector storage: in memory

## Debugging

Set `SHOW_RETRIEVED_TEXT = True` in `main.py` to inspect retrieved passages.

## Limitations

- The index is rebuilt on every run, making embedding API requests again.
- Notes are sent to Google's API for embedding.
- Retrieved passages and questions are sent to Gemini for answering.
- Top-k retrieval can return passages that do not answer the question.
- Citations and insufficient-evidence responses are not guaranteed correct.
- Questions are independent; conversation history is not retained.
- Supports text files only.

## Evaluation

Use the fixed six-question evaluation set to check retrieval,
answer correctness, citation support, and invented details.
Record actual results rather than assuming success.