import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_google_genai import ChatGoogleGenerativeAI

from prompt import prompt
from retrieval import open_index

PROJECT_DIR = Path(__file__).parent
FRONTEND_FILE = PROJECT_DIR / "frontend" / "index.html"
MODEL_NAME = "gemini-3.5-flash-lite"
HOST = "127.0.0.1"
PORT = 8000

load_dotenv(PROJECT_DIR / ".env")

vector_store = open_index()
model = ChatGoogleGenerativeAI(model=MODEL_NAME)
answer_chain = prompt | model | StrOutputParser()


def get_index_summary() -> dict:
    records = vector_store.get(include=["metadatas"])
    metadatas = records.get("metadatas") or []

    by_source: dict[str, dict] = {}
    for meta in metadatas:
        src = meta.get("source", "unknown")
        page = meta.get("page_number")
        entry = by_source.setdefault(src, {"name": src, "chunks": 0, "pages": set()})
        entry["chunks"] += 1
        if page is not None:
            entry["pages"].add(page)

    sources = [
        {
            "name": item["name"],
            "chunks": item["chunks"],
            "pages": len(item["pages"]),
        }
        for item in sorted(by_source.values(), key=lambda x: x["name"])
    ]
    return {
        "model": MODEL_NAME,
        "total_chunks": len(metadatas),
        "sources": sources,
    }


def query_study_notes(question: str, source: str | None, top_k: int) -> dict:
    k = max(1, min(int(top_k), 6))
    if source:
        documents = vector_store.similarity_search(
            question,
            filter={"source": source},
            k=k,
        )
    else:
        documents = vector_store.similarity_search(question, k=k)

    if not documents:
        return {
            "answer": "I couldn't find that information in the retrieved PDF passages.",
            "sources": [],
        }

    context = "\n\n".join(
        f"[S{index}]\n{doc.page_content}"
        for index, doc in enumerate(documents, start=1)
    )
    answer = answer_chain.invoke({"context": context, "question": question})

    sources = [
        {
            "label": f"S{index}",
            "source": doc.metadata.get("source", "unknown"),
            "page_number": doc.metadata.get("page_number", "?"),
            "chunk_id": doc.metadata.get("chunk_id", f"chunk_{index}"),
            "content": doc.page_content,
        }
        for index, doc in enumerate(documents, start=1)
    ]
    return {"answer": answer, "sources": sources}


class StudyAssistantHandler(BaseHTTPRequestHandler):
    def _send_json(self, status_code: int, payload: dict):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, status_code: int, content: bytes):
        self.send_response(status_code)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            if not FRONTEND_FILE.is_file():
                self._send_json(404, {"error": "Frontend file not found."})
                return
            self._send_html(200, FRONTEND_FILE.read_bytes())
            return

        if parsed.path == "/api/status":
            try:
                self._send_json(200, get_index_summary())
            except Exception as error:
                self._send_json(500, {"error": str(error)})
            return

        self._send_json(404, {"error": "Not found"})

    def do_POST(self):
        parsed = urlparse(self.path)
        if parsed.path != "/api/ask":
            self._send_json(404, {"error": "Not found"})
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            data = json.loads(raw.decode("utf-8"))
        except (ValueError, json.JSONDecodeError):
            self._send_json(400, {"error": "Invalid JSON body."})
            return

        question = (data.get("question") or "").strip()
        if not question:
            self._send_json(400, {"error": "Question cannot be empty."})
            return

        selected_source = (data.get("source") or "").strip() or None
        top_k = data.get("top_k", 3)

        try:
            result = query_study_notes(question, selected_source, top_k)
            self._send_json(200, result)
        except Exception as error:
            self._send_json(500, {"error": str(error)})

    def log_message(self, format, *args):
        print(f"[server] {self.address_string()} - {format % args}")


def main():
    summary = get_index_summary()
    print(
        f"Multi-PDF Study Assistant running at http://{HOST}:{PORT} "
        f"({len(summary['sources'])} PDFs, {summary['total_chunks']} chunks)"
    )
    server = ThreadingHTTPServer((HOST, PORT), StudyAssistantHandler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
