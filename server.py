"""
Flask server — Corrective RAG pipeline with SSE streaming progress.
"""
import os
import json
import queue
import threading
from flask import Flask, request, jsonify, send_from_directory, send_file, Response, stream_with_context
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__, static_folder="static")

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
DATA_MODE = os.getenv("DATA_MODE", "CSRD")
PDF_PATH = os.path.join(DATA_DIR, f"{DATA_MODE}.pdf")

ALLOWED_MODES = {"LOCAL", "API"}


@app.route("/api/model-mode", methods=["GET"])
def get_model_mode():
    """Return the current MODEL_MODE (LOCAL or API)."""
    return jsonify({"mode": os.getenv("MODEL_MODE", "LOCAL")})


@app.route("/api/model-mode", methods=["POST"])
def set_model_mode():
    """Switch MODEL_MODE at runtime (no server restart required)."""
    data = request.get_json()
    mode = (data or {}).get("mode", "").upper()
    if mode not in ALLOWED_MODES:
        return jsonify({"error": f"Invalid mode '{mode}'. Choose LOCAL or API."}), 400
    os.environ["MODEL_MODE"] = mode
    print(f"🔄 MODEL_MODE switched to {mode}")
    return jsonify({"mode": mode})


@app.route("/")
def index():
    return send_from_directory("static", "index.html")


@app.route("/api/pdf")
def serve_pdf():
    if not os.path.exists(PDF_PATH):
        return jsonify({"error": f"PDF not found: {PDF_PATH}"}), 404
    return send_file(PDF_PATH, mimetype="application/pdf")


@app.route("/api/chat", methods=["POST"])
def chat():
    """
    SSE endpoint — streams pipeline progress events, then the final answer.

    Event types emitted:
      progress  — pipeline stage updates (retrieve, grade, generate…)
      result    — final JSON payload  { answer, is_idk, sources }
      error     — something went wrong
    """
    data = request.get_json()
    question = (data or {}).get("question", "").strip()
    if not question:
        return jsonify({"error": "No question provided"}), 400

    # Per-request event queue
    event_q: queue.Queue = queue.Queue()

    def sse_event(name: str, payload: dict) -> str:
        """Format a single SSE message."""
        return f"event: {name}\ndata: {json.dumps(payload)}\n\n"

    def run_pipeline():
        """Execute the graph in a background thread, emitting SSE events."""
        # Import here to avoid circular issues at module load
        import nodes
        from graph import graph

        def emit(event: str, data: dict):
            event_q.put(sse_event("progress", {"event": event, **data}))

        nodes.set_emit(emit)

        try:
            inputs = {"question": question}
            result = {}
            for output in graph.stream(inputs):
                for key, value in output.items():
                    result.update(value)

            answer = result.get("generation", "")
            documents = result.get("documents", [])

            idk_phrases = [
                "i cannot answer",
                "i don't know",
                "cannot answer this question",
                "don't have enough",
                "no relevant",
            ]
            is_idk = any(p in answer.lower() for p in idk_phrases)

            sources = []
            seen_pages = set()
            for doc in documents:
                page = doc.metadata.get("page", 0)
                if page in seen_pages:
                    continue
                seen_pages.add(page)
                sources.append({
                    "page": page,
                    "text_snippet": doc.page_content[:300],
                    "full_text": doc.page_content,
                })
            sources.sort(key=lambda s: s["page"])

            event_q.put(sse_event("result", {
                "answer": answer,
                "is_idk": is_idk,
                "sources": sources if not is_idk else [],
            }))
        except Exception as exc:
            event_q.put(sse_event("error", {"message": str(exc)}))
        finally:
            nodes.set_emit(None)
            event_q.put(None)  # Sentinel — stream is done

    thread = threading.Thread(target=run_pipeline, daemon=True)
    thread.start()

    def generate():
        while True:
            item = event_q.get()
            if item is None:
                break
            yield item

    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


if __name__ == "__main__":
    # Pre-load vectorstore + embedding model before the first request
    print("⚙️  Pre-loading vectorstore…")
    from ingest import get_vectorstore
    get_vectorstore()
    print(f"\n📄 Serving PDF: {PDF_PATH}")
    print(f"🌐 Open http://localhost:5000 in your browser\n")
    app.run(debug=False, port=5000, threaded=True)
