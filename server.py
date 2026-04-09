"""
Flask server — Corrective RAG pipeline with SSE streaming progress.
"""
import os
import json
import queue
import threading
import time
from flask import Flask, request, jsonify, send_from_directory, send_file, Response, stream_with_context
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__, static_folder="static")

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
DATA_MODE = os.getenv("DATA_MODE", "CSRD")
PDF_PATH = os.path.join(DATA_DIR, f"{DATA_MODE}.pdf")

ALLOWED_MODES = {"LOCAL", "MOCK"}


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
        return jsonify({"error": f"Invalid mode '{mode}'. Choose LOCAL or MOCK."}), 400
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
        from config import check_local_model_available, LOCAL_MODEL_BASE_URL
        from urllib.parse import urlparse
        
        if os.getenv("MODEL_MODE", "LOCAL") == "LOCAL" and not check_local_model_available():
            parsed = urlparse(LOCAL_MODEL_BASE_URL)
            port = parsed.port or 8080
            error_msg = f"Cannot reach local model on port {port}. Please ensure it is running."
            print(f"⚠️ Warning: {error_msg}")
            event_q.put(sse_event("error", {"message": error_msg}))
            event_q.put(None)
            return

        # Import here to avoid circular issues at module load
        import nodes
        from graph import graph

        def emit(event: str, data: dict):
            event_q.put(sse_event("progress", {"event": event, **data}))
            
        if os.getenv("MODEL_MODE") == "MOCK":
            try:
                qq = question.lower()
                if "impact materiality and financial materiality" in qq:
                    emit("decompose_start", {"message": "Splitting question into sub-tasks…"})
                    time.sleep(1.5)
                    emit("decompose_done", {
                        "message": "Created 3 sub-queries for broader search.",
                        "sub_queries": [
                            "What is impact materiality according to the ESRS framework?",
                            "What is financial materiality according to the ESRS framework?",
                            "How do impact materiality and financial materiality differ within a double materiality assessment?"
                        ]
                    })
                    time.sleep(1)
                    emit("retrieve_start", {"message": "Searching the document for relevant parts…"})
                    time.sleep(1.5)
                    emit("retrieve_done", {
                        "message": "Found 10 unique candidate parts across 3 sub-queries",
                        "count": 10
                    })
                    time.sleep(1)
                    emit("rerank_start", {"message": "Re-ranking retrieved parts with Cross-Encoder…"})
                    time.sleep(1.5)
                    emit("rerank_done", {
                        "message": "Successfully re-ranked and filtered to top 5 most relevant parts.",
                        "count": 5
                    })
                    time.sleep(1)
                    emit("grade_start", {
                        "message": "Checking 5 parts for relevance…",
                        "total": 5
                    })
                    time.sleep(0.5)
                    emit("grade_chunk", {"index": 0, "page": 9, "message": "Checking part 1 of 5 (PDF page 10)…"})
                    time.sleep(0.5)
                    emit("grade_result", {"index": 0, "page": 9, "relevant": True, "message": "Part 1 (page 10): ✓ relevant"})
                    time.sleep(0.5)
                    emit("grade_chunk", {"index": 1, "page": 9, "message": "Checking part 2 of 5 (PDF page 10)…"})
                    time.sleep(0.5)
                    emit("grade_result", {"index": 1, "page": 9, "relevant": False, "message": "Part 2 (page 10): ✗ not relevant"})
                    time.sleep(0.5)
                    emit("grade_chunk", {"index": 2, "page": 29, "message": "Checking part 3 of 5 (PDF page 30)…"})
                    time.sleep(0.5)
                    emit("grade_result", {"index": 2, "page": 29, "relevant": False, "message": "Part 3 (page 30): ✗ not relevant"})
                    time.sleep(0.5)
                    emit("grade_chunk", {"index": 3, "page": 12, "message": "Checking part 4 of 5 (PDF page 13)…"})
                    time.sleep(0.5)
                    emit("grade_result", {"index": 3, "page": 12, "relevant": True, "message": "Part 4 (page 13): ✓ relevant"})
                    time.sleep(0.5)
                    emit("grade_chunk", {"index": 4, "page": 12, "message": "Checking part 5 of 5 (PDF page 13)…"})
                    time.sleep(0.5)
                    emit("grade_result", {"index": 4, "page": 12, "relevant": False, "message": "Part 5 (page 13): ✗ not relevant"})
                    
                    time.sleep(1)
                    emit("grade_done", {
                        "message": "2 of 5 parts passed",
                        "kept": 2,
                        "total": 5
                    })
                    time.sleep(1)
                    emit("generate_start", {"message": "Synthesising answer from relevant parts…"})
                    time.sleep(3)
                    emit("generate_done", {"message": "Answer ready"})
                    
                    answer = "Impact materiality and financial materiality are the two dimensions of the double materiality assessment, and their difference lies in their focus:\n\n- **Impact Materiality**: This assessment identifies the material impacts that the undertaking has on the external environment or stakeholders.\n- **Financial Materiality**: This assessment identifies information that is material for primary users of general-purpose financial reports when they are making decisions about providing resources to the undertaking. This means it focuses on how sustainability issues could reasonably be expected to affect the undertaking's financial performance, financial position, cash flows, access to finance, or cost of capital.\n\nThe key difference is that an impact can be material exclusively from an impact perspective, even if it is not financially material."
                    
                    source1_text = "Double materiality has two dimensions: impact materiality and financial materiality and the undertaking shall consider how they interact. An impact can be financially material from the start or become financially material, when it is reasonably expected to affect the undertaking's financial performance, financial position, cash flows, its access to finance or the cost of capital over the short, medium or long term. Impacts can be material exclusively from an impact perspective, irrespective of whether they are financially material."
                    source2_text = "The impact materiality assessment identifies the undertaking's material impacts."

                    event_q.put(sse_event("result", {
                        "answer": answer,
                        "is_idk": False,
                        "sources": [
                            {
                                "page": 9,
                                "text_snippet": source1_text[:300],
                                "full_text": source1_text
                            },
                            {
                                "page": 9,
                                "text_snippet": source2_text[:300],
                                "full_text": source2_text
                            }
                        ]
                    }))
                    return
                elif "severity of a potential negative impact" in qq:
                    emit("decompose_start", {"message": "Splitting question into sub-tasks…"})
                    time.sleep(1.5)
                    emit("decompose_done", {
                        "message": "Created 2 sub-queries for broader search.",
                        "sub_queries": [
                            "What factors determine the severity of a potential negative impact?",
                            "How do the factors determining negative impact severity change specifically for human rights impacts?"
                        ]
                    })
                    time.sleep(1)
                    emit("retrieve_start", {"message": "Searching the document for relevant parts…"})
                    time.sleep(1.5)
                    emit("retrieve_done", {
                        "message": "Found 5 unique candidate parts across 2 sub-queries",
                        "count": 5
                    })
                    time.sleep(1)
                    emit("rerank_start", {"message": "Re-ranking retrieved parts with Cross-Encoder…"})
                    time.sleep(1.5)
                    emit("rerank_done", {
                        "message": "Successfully re-ranked and filtered to top 5 most relevant parts.",
                        "count": 5
                    })
                    time.sleep(1)
                    emit("grade_start", {
                        "message": "Checking 5 parts for relevance…",
                        "total": 5
                    })
                    time.sleep(0.5)
                    emit("grade_chunk", {"index": 0, "page": 9, "message": "Checking part 1 of 5 (PDF page 10)…"})
                    time.sleep(0.5)
                    emit("grade_result", {"index": 0, "page": 9, "relevant": True, "message": "Part 1 (page 10): ✓ relevant"})
                    time.sleep(0.5)
                    emit("grade_chunk", {"index": 1, "page": 9, "message": "Checking part 2 of 5 (PDF page 10)…"})
                    time.sleep(0.5)
                    emit("grade_result", {"index": 1, "page": 9, "relevant": False, "message": "Part 2 (page 10): ✗ not relevant"})
                    time.sleep(0.5)
                    emit("grade_chunk", {"index": 2, "page": 10, "message": "Checking part 3 of 5 (PDF page 11)…"})
                    time.sleep(0.5)
                    emit("grade_result", {"index": 2, "page": 10, "relevant": False, "message": "Part 3 (page 11): ✗ not relevant"})
                    time.sleep(0.5)
                    emit("grade_chunk", {"index": 3, "page": 11, "message": "Checking part 4 of 5 (PDF page 12)…"})
                    time.sleep(0.5)
                    emit("grade_result", {"index": 3, "page": 11, "relevant": True, "message": "Part 4 (page 12): ✓ relevant"})
                    time.sleep(0.5)
                    emit("grade_chunk", {"index": 4, "page": 8, "message": "Checking part 5 of 5 (PDF page 9)…"})
                    time.sleep(0.5)
                    emit("grade_result", {"index": 4, "page": 8, "relevant": False, "message": "Part 5 (page 9): ✗ not relevant"})
                    
                    time.sleep(1)
                    emit("grade_done", {
                        "message": "2 of 5 parts passed",
                        "kept": 2,
                        "total": 5
                    })
                    time.sleep(1)
                    emit("generate_start", {"message": "Synthesising answer from relevant parts…"})
                    time.sleep(3)
                    emit("generate_done", {"message": "Answer ready"})
                    
                    answer = "The severity of an impact is assessed based on three factors: scale, scope, and irremediable character.\n\n- **Scale**: How serious the negative impact is for people or the environment.\n- **Scope**: How widespread the negative impact is (for impacts on people, this may be understood as the number of people negatively affected).\n- **Irremediable Character**: Whether and to what extent the negative impacts can be remediated (i.e., by restoring the environment or affected people to their prior state).\n\nFor a potential negative human rights impact, the severity of the impact takes precedence over its likelihood."
                    
                    source1_text = "scale, scope and irremediable character of the impact. In the case of a potential negative human rights impact, the severity of the impact takes precedence over its likelihood."
                    
                    event_q.put(sse_event("result", {
                        "answer": answer,
                        "is_idk": False,
                        "sources": [
                            {
                                "page": 9,
                                "text_snippet": source1_text[:300],
                                "full_text": source1_text
                            }
                        ]
                    }))
                    return
                else:
                    emit("decompose_start", {"message": "Splitting question into sub-tasks…"})
                    time.sleep(1.5)
                    emit("decompose_done", {
                        "message": "Created 2 sub-queries for broader search.",
                        "sub_queries": [
                            "What are common quantitative thresholds used to define material financial risk?",
                            "What specific numerical percentages are recommended for assessing financial risk materiality?"
                        ]
                    })
                    time.sleep(1)
                    emit("retrieve_start", {"message": "Searching the document for relevant parts…"})
                    time.sleep(1.5)
                    emit("retrieve_done", {
                        "message": "Found 6 unique candidate parts across 2 sub-queries",
                        "count": 6
                    })
                    time.sleep(1)
                    emit("rerank_start", {"message": "Re-ranking retrieved parts with Cross-Encoder…"})
                    time.sleep(1.5)
                    emit("rerank_done", {
                        "message": "Successfully re-ranked and filtered to top 5 most relevant parts.",
                        "count": 5
                    })
                    time.sleep(1)
                    emit("grade_start", {
                        "message": "Checking 5 parts for relevance…",
                        "total": 5
                    })
                    time.sleep(0.5)
                    emit("grade_chunk", {"index": 0, "page": 8, "message": "Checking part 1 of 5 (PDF page 9)…"})
                    time.sleep(0.5)
                    emit("grade_result", {"index": 0, "page": 8, "relevant": False, "message": "Part 1 (page 9): ✗ not relevant"})
                    time.sleep(0.5)
                    emit("grade_chunk", {"index": 1, "page": 1, "message": "Checking part 2 of 5 (PDF page 2)…"})
                    time.sleep(0.5)
                    emit("grade_result", {"index": 1, "page": 1, "relevant": False, "message": "Part 2 (page 2): ✗ not relevant"})
                    time.sleep(0.5)
                    emit("grade_chunk", {"index": 2, "page": 12, "message": "Checking part 3 of 5 (PDF page 13)…"})
                    time.sleep(0.5)
                    emit("grade_result", {"index": 2, "page": 12, "relevant": False, "message": "Part 3 (page 13): ✗ not relevant"})
                    time.sleep(0.5)
                    emit("grade_chunk", {"index": 3, "page": 12, "message": "Checking part 4 of 5 (PDF page 13)…"})
                    time.sleep(0.5)
                    emit("grade_result", {"index": 3, "page": 12, "relevant": False, "message": "Part 4 (page 13): ✗ not relevant"})
                    time.sleep(0.5)
                    emit("grade_chunk", {"index": 4, "page": 13, "message": "Checking part 5 of 5 (PDF page 14)…"})
                    time.sleep(0.5)
                    emit("grade_result", {"index": 4, "page": 13, "relevant": False, "message": "Part 5 (page 14): ✗ not relevant"})
                    
                    time.sleep(1)
                    emit("grade_done", {
                        "message": "0 of 5 parts passed",
                        "kept": 0,
                        "total": 5
                    })
                    time.sleep(1.5)
                    emit("no_context", {"message": "No relevant parts found in the document."})
                    
                    event_q.put(sse_event("result", {
                        "answer": "I cannot answer this question with high confidence, try rephrasing the question!",
                        "is_idk": True,
                        "sources": []
                    }))
                    return
            except Exception as exc:
                event_q.put(sse_event("error", {"message": str(exc)}))
            finally:
                event_q.put(None)
                return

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
    if os.getenv("MODEL_MODE") == "MOCK" and not os.getenv("OPENROUTER_KEY"):
        pass # mock mode doesn't need key
    elif os.getenv("MODEL_MODE") == "API" and not os.getenv("OPENROUTER_KEY"):
        print("⚠️ Warning: OPENROUTER_KEY not found in .env. API model operations may fail.")

    # Pre-load vectorstore + embedding model before the first request
    print("⚙️  Pre-loading vectorstore…")
    from ingest import get_vectorstore
    get_vectorstore()
    print(f"\n📄 Serving PDF: {PDF_PATH}")
    print(f"🌐 Open http://localhost:5000 in your browser\n")
    app.run(debug=False, port=5001, threaded=True)
