# Multi-PDF Study Assistant

A terminal RAG application that answers questions from text-based PDFs
with source references and physical PDF page numbers.

## Features

- Extracts text page by page
- Splits pages into chunks while preserving source metadata
- Stores embeddings, text, and metadata locally in Chroma
- Reopens the index without re-embedding documents
- Searches all indexed PDFs or one selected file
- Generates answers with passage citations
- Acknowledges insufficient evidence

## Setup

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Create `.env` containing:

```dotenv
GOOGLE_API_KEY=your_api_key_here
```

Keep `.env` excluded from Git. Place text-based PDFs in `pdfs/`.

## Build the Index

```bash
python ingest.py
```

This extracts PDF text, creates chunks, requests embeddings from Google,
and saves the index in `vector_store/`.

## Ask Questions

```bash
python main.py
```

Enter a question, then a PDF filename or `all`.
Pressing Enter at the filename prompt also searches all PDFs.
Type `exit` at the question prompt to quit.

## Settings

- Chunk size: 700 characters
- Target overlap: 100 characters
- Embedding model: gemini-embedding-2-preview
- Embedding dimensions: 768
- Retrieved chunks: 3
- Chroma collection: study_notes

## Updating Documents

The index does not automatically detect PDF changes.

Stop the application, move the existing vector_store folder to a backup
location, and run ingest.py again. Verify the rebuilt index before
removing the backup.

Keep the embedding model and dimensions consistent between indexing
and retrieval.

## Limitations

- No OCR for scanned pages.
- PDF extraction can distort formulas, tables, and reading order.
- Citations use physical PDF positions, not printed page labels.
- Similar passages may not contain an answer.
- Generated claims and citations require verification.
- Inaccurate source material can produce inaccurate answers.
- Questions are independent; conversation history is not retained.
- Document text is sent to Google for embedding.
- Questions and retrieved passages are sent to Google for answering.

## Evaluation

Tests covered precision, regularization, SMOTE, chronological splits,
missing information, and partially answerable questions.

Testing identified an overly absolute statement about Ridge in the
source notes. Correct the source, rebuild the index, and retest.