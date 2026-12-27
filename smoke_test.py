"""Run live API verification against the running Compose stack (standard library)."""
import json
from pathlib import Path
import re
import urllib.request

BASE = "http://127.0.0.1:8000"
DOCS = Path(__file__).resolve().parent / "backend" / "docs"


def request(path, payload=None):
    """Return a JSON response; fail on non-success HTTP status."""
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(BASE + path, data=data,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as response:
        return json.load(response)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def main():
    """Check health, real ingestion, retrieval/generation and empty-context fallback."""
    health = request("/health")
    require(health["status"] == "ok" and health["ollama"] == "connected"
            and health["chromadb"] == "up", f"Unhealthy stack: {health}")
    print("PASS: health", health, flush=True)
    print("Indexing documents (first run may download embeddings)...", flush=True)
    indexed = request("/ingest", {})
    stats = request("/stats")
    files = list(DOCS.glob("*.txt"))
    count = sum(sum(bool(t.strip()) for t in re.split(r"\n\s*\n", p.read_text(encoding="utf-8-sig"))) for p in files)
    require(stats["document_count"] == len(files) and stats["chunk_count"] == count,
            f"Unexpected index: {stats}; ingest: {indexed}")
    print("PASS: index", stats, flush=True)
    question = "Which Python library validates request body fields in FastAPI?"
    answer = request("/ask", {"question": question, "n_results": 3, "max_distance": 0.55})
    print("Live answer:", json.dumps(answer, indent=2), flush=True)
    require("pydantic" in answer["answer"].lower() and bool(answer["sources"]),
            "Expected Pydantic and at least one retrieved source; manually inspect.")
    require(any("pydantic" in s["text"].lower() for s in answer["sources"]),
            "No retrieved source mentions Pydantic.")
    print("PASS: expected grounded answer and evidence (review all claims manually).")
    if not re.search(r"\[S\d+\]", answer["answer"]):
        print("WARNING: generated answer has no numbered citation; inspect sources.")
    outside = request("/ask", {"question": "What is the capital of Argentina?",
                              "max_distance": 0.01, "n_results": 3})
    require(outside["chunks_retrieved"] == 0 and not outside["sources"]
            and outside["confidence"] == "low", f"Expected no-context fallback: {outside}")
    print("PASS: strict-threshold fallback", outside)
    print("Live API checks completed. Verify Streamlit manually and inspect citations.")


if __name__ == "__main__":
    main()
