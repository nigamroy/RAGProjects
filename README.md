# RAG Projects

A curated collection of hands-on Retrieval-Augmented Generation (RAG) projects built with Python, LangChain, and Google Gemini.

## Projects

| Project | Description | Interfaces | Stack |
|---|---|---|---|
| [Ask Your Notes](./Ask%20Your%20Notes/) | Grounded Q&A over local `.txt` notes with inline `[S#]` citations and fallback handling | CLI (`main.py`), Streamlit UI (`app.py`) | LangChain, Gemini (`gemini-embedding-2-preview` & `gemini-3.5-flash-lite`), In-Memory Vector Store |
| [Multi-PDF Study Assistant](./Multi-PDF%20Study%20Assistant/) | Multi-PDF Q&A with persistent Chroma index, per-PDF metadata filtering, and physical PDF page citations | CLI (`main.py`), Web UI (`server.py`) | LangChain, ChromaDB, `pypdf`, Gemini (`gemini-embedding-2-preview` & `gemini-3.5-flash-lite`) |

## Quick Start

Each project is self-contained inside its own folder with its own `requirements.txt`, `.env.example`, and `README.md`.

```bash
git clone https://github.com/nigamroy/RAGProjects.git
cd RAGProjects
```

Open any project folder and follow its README to set up a virtual environment, add your API key to `.env`, and run it.

## Repository Hygiene

- Real `.env` files, virtual environments (`.venv/`), caches (`__pycache__/`), and editor configs (`.vscode/`) are excluded via `.gitignore`.
- Never commit API keys or secrets—always copy `.env.example` to `.env` locally.

## Planned Additions

More RAG projects (persistent vector stores, hybrid search, document loaders, evaluation pipelines, etc.) will be added to this repository over time.
