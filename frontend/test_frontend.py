"""Offline tests of the frontend HTTP adapter using simulated HTTP responses."""
import json
import unittest
import httpx
from api_client import ApiError, RagClient


class ClientTests(unittest.TestCase):
    def make_client(self, handler):
        http = httpx.Client(transport=httpx.MockTransport(handler))
        self.addCleanup(http.close)
        return RagClient("http://backend:8000", http=http)

    def test_health_and_stats(self):
        def handler(request):
            self.assertEqual(request.url.host, "backend")
            self.assertEqual(request.method, "GET")
            if request.url.path == "/health":
                return httpx.Response(200, json={"status": "ok", "chromadb": "up", "ollama": "connected"})
            self.assertEqual(request.url.path, "/stats")
            return httpx.Response(200, json={"document_count": 6, "chunk_count": 18})
        client = self.make_client(handler)
        self.assertEqual(client.health()["ollama"], "connected")
        self.assertEqual(client.stats()["chunk_count"], 18)

    def test_degraded_health_preserves_details(self):
        client = self.make_client(lambda r: httpx.Response(503, json={"status": "degraded", "details": ["Model missing"]}))
        self.assertEqual(client.health()["details"], ["Model missing"])

    def test_ingest(self):
        def handler(request):
            self.assertEqual((request.method, request.url.path), ("POST", "/ingest"))
            return httpx.Response(200, json={"document_count": 6, "chunk_count": 18})
        self.assertEqual(self.make_client(handler).ingest()["document_count"], 6)

    def test_ask_uses_backend_defaults_and_keeps_evidence(self):
        result = {"answer": "Pydantic validates fields.", "sources": [{"label": "S1", "source_file": "04_fastapi.txt", "distance": 0.23}],
                  "warnings": ["No numbered citations"], "confidence": "high", "model": "llama3.2:1b", "chunks_retrieved": 1}
        def handler(request):
            self.assertEqual((request.method, request.url.path), ("POST", "/ask"))
            self.assertEqual(json.loads(request.content), {"question": "What validates fields?"})
            return httpx.Response(200, json=result)
        self.assertEqual(self.make_client(handler).ask(" What validates fields? "), result)

    def test_blank_or_long_questions(self):
        def handler(request):
            self.fail("Invalid questions must not call the backend")
        client = self.make_client(handler)
        for question in (" ", "x" * 1001):
            with self.assertRaises(ApiError):
                client.ask(question)

    def test_backend_failure(self):
        client = self.make_client(lambda r: httpx.Response(503, json={"detail": "Ollama unavailable."}))
        with self.assertRaisesRegex(ApiError, "503"):
            client.ask("What is FastAPI?")

    def test_connection_error(self):
        def handler(request):
            raise httpx.ConnectError("simulated refused", request=request)
        with self.assertRaisesRegex(ApiError, "Cannot reach"):
            self.make_client(handler).health()

    def test_timeout(self):
        def handler(request):
            raise httpx.ReadTimeout("simulated timeout", request=request)
        with self.assertRaisesRegex(ApiError, "too long"):
            self.make_client(handler).ask("Test")

    def test_invalid_answer_response(self):
        client = self.make_client(lambda r: httpx.Response(200, json={"answer": "missing sources"}))
        with self.assertRaisesRegex(ApiError, "incomplete"):
            client.ask("Test")

    def test_invalid_json(self):
        client = self.make_client(lambda r: httpx.Response(502, text="bad gateway"))
        with self.assertRaisesRegex(ApiError, "invalid response"):
            client.health()


if __name__ == "__main__":
    unittest.main(verbosity=2)
