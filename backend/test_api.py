"""HTTP-level regression tests using simulated local dependencies."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import httpx
from fastapi.testclient import TestClient
import main as api
import rag


def candidate(distance, filename, text):
    return {"source": filename, "chunk_index": 1, "text": text, "distance": distance}


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.service = api.RAGService(db_path=Path(self.tmp.name), http=Mock())
        self.service._client = Mock()
        self.service._model = Mock()
        self.collection = Mock()
        self.collection.name = "course_rag_test"
        self.collection.count.return_value = 2
        self.collection.get.return_value = {"metadatas": [{"source": "fastapi.txt"}, {"source": "python.txt"}]}
        self.service._client.get_collection.return_value = self.collection
        self.service.http.get.return_value.json.return_value = {"models": [{"name": rag.OLLAMA_MODEL}]}
        self.service.http.post.return_value.json.return_value = {"message": {"content": "Pydantic validates fields. [S1]"}}
        self.client = TestClient(api.create_app(self.service))
        self.addCleanup(self.client.close)

    def index(self):
        self.service.active_path.write_text(self.collection.name, encoding="utf-8")

    def test_swagger_and_openapi(self):
        self.assertEqual(self.client.get("/docs").status_code, 200)
        paths = self.client.get("/openapi.json").json()["paths"]
        self.assertEqual(set(paths), {"/", "/ask", "/ingest", "/stats", "/health"})

    def test_root(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "running")
        self.assertEqual(response.json()["docs"], "/docs")

    def test_missing_model(self):
        self.service.http.get.return_value.json.return_value = {"models": []}
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["ollama"], "down")

    def test_empty_index(self):
        self.assertEqual(self.client.get("/stats").json()["document_count"], 0)
        result = self.client.post("/ask", json={"question": "What is FastAPI?"})
        self.assertEqual(result.status_code, 200)
        self.assertIn("No documents ingested", result.json()["answer"])
        self.assertEqual(result.json()["sources"], [])
        self.service.http.post.assert_not_called()

    def test_validation(self):
        for body in ({"question": ""}, {"question": "  "}, {}, {"question": "Valid", "n_results": 0},
                     {"question": "Valid", "n_results": 11}, {"question": "Valid", "max_distance": 0}):
            with self.subTest(body=body):
                self.assertEqual(self.client.post("/ask", json=body).status_code, 422)

    def test_ingest_and_stats(self):
        with patch.object(rag, "ingest", return_value=self.collection):
            result = self.client.post("/ingest")
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.json()["status"], "indexed")
        self.assertEqual(self.client.get("/stats").json()["chunk_count"], 2)
        self.assertEqual(self.client.get("/stats").json()["document_count"], 2)
        self.assertEqual(self.service.active_path.read_text(), self.collection.name)

    def test_ask_filters_context_and_respects_parameters(self):
        self.index()
        good = candidate(.23, "fastapi.txt", "Pydantic validates fields.")
        bad = candidate(.9, "irrelevant.txt", "NOT_RELEVANT")
        with patch.object(rag, "retrieve", return_value=[good, bad]) as retrieve:
            r = self.client.post("/ask", json={"question": "  What validates fields?  ", "n_results": 2, "max_distance": .55})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["confidence"], "high")
        self.assertEqual(r.json()["chunks_retrieved"], 1)
        self.assertEqual(r.json()["sources"][0]["source_file"], "fastapi.txt")
        self.assertEqual(retrieve.call_args.args[-2:], ("What validates fields?", 2))
        body = self.service.http.post.call_args.kwargs["json"]
        self.assertNotIn("NOT_RELEVANT", str(body))

    def test_embedding_model_change_requires_reingest(self):
        self.index()
        marker = self.service.db_path / f"{self.collection.name}.embedding_model.txt"
        marker.write_text("different-model", encoding="utf-8")
        response = self.client.post("/ask", json={"question": "What is FastAPI?"})
        self.assertEqual(response.status_code, 200)
        self.assertIn("Call POST /ingest", response.json()["answer"])
        self.service.http.post.assert_not_called()

    def test_no_relevant_chunks(self):
        self.index()
        with patch.object(rag, "retrieve", return_value=[candidate(.9, "off.txt", "irrelevant")]):
            r = self.client.post("/ask", json={"question": "Unrelated"})
        self.assertEqual(r.json()["confidence"], "low")
        self.assertEqual(r.json()["sources"], [])
        self.service.http.post.assert_not_called()

    def test_healthy(self):
        r = self.client.get("/health")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["chromadb"], "up")
        self.assertEqual(r.json()["ollama"], "connected")

    def test_ollama_unavailable(self):
        self.index()
        self.service.http.get.side_effect = httpx.ConnectError("simulated offline")
        self.assertEqual(self.client.get("/health").status_code, 503)
        self.assertEqual(self.client.get("/health").json()["ollama"], "down")
        self.assertEqual(self.client.post("/ask", json={"question": "What is FastAPI?"}).status_code, 503)

    def test_chroma_unavailable(self):
        self.service._client.heartbeat.side_effect = RuntimeError("simulated unavailable")
        with self.assertLogs(api.logger, level="ERROR"):
            r = self.client.get("/health")
        self.assertEqual(r.status_code, 503)
        self.assertEqual(r.json()["chromadb"], "down")
        self.assertEqual(r.json()["ollama"], "connected")

    def test_cors_preflight(self):
        r = self.client.options("/ask", headers={"Origin": "http://localhost:8501",
                                "Access-Control-Request-Method": "POST",
                                "Access-Control-Request-Headers": "content-type"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.headers["access-control-allow-origin"], "http://localhost:8501")


if __name__ == "__main__":
    unittest.main(verbosity=2)
