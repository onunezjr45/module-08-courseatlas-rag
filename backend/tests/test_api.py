"""Three explicit pytest endpoint-contract tests for CI.

Mock the external dependency boundary: the API contract is exercised through
FastAPI TestClient, but no real ChromaDB index or Ollama server is required.
"""
from unittest.mock import Mock
from fastapi.testclient import TestClient
from main import create_app
from schemas import StatsResponse


def make_client():
    service = Mock()
    service.check_chroma.return_value = None
    service.check_ollama.return_value = None
    service.stats.return_value = StatsResponse(
        document_count=6, chunk_count=18,
        embedding_model="all-MiniLM-L6-v2", model="llama3.2:1b"
    )
    return TestClient(create_app(service))


def test_root():
    with make_client() as client:
        response = client.get("/")
        assert response.status_code == 200
        assert response.json()["status"] == "running"


def test_health():
    with make_client() as client:
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert data["chromadb"] == "up"
        assert data["ollama"] == "connected"
        assert "model" in data


def test_stats():
    with make_client() as client:
        response = client.get("/stats")
        assert response.status_code == 200
        data = response.json()
        assert data["document_count"] == 6
        assert data["chunk_count"] == 18
