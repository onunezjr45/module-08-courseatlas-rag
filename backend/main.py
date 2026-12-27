"""FastAPI API for the guardrailed course-note RAG pipeline."""
import logging
from threading import RLock

import httpx
from fastapi import FastAPI, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware

import rag
from config import settings
from schemas import AskRequest, AskResponse, Source, StatsResponse, IngestResponse, HealthResponse, ErrorResponse, RootResponse

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG if settings.DEBUG else logging.INFO)


class RAGService:
    """Lazy local dependencies; durable active collection; one worker for local use."""

    def __init__(self, db_path=rag.DB, docs_path=rag.DOCS, http=httpx):
        self.db_path = db_path
        self.docs_path = docs_path
        self.http = http
        self._client = None
        self._model = None
        self.lock = RLock()

    def client(self):
        if self._client is None:
            import chromadb
            self._client = chromadb.PersistentClient(path=str(self.db_path))
        return self._client

    def embedding_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(rag.EMBED_MODEL)
        return self._model

    @property
    def active_path(self):
        return self.db_path / "active_collection.txt"

    def active_collection(self):
        client = self.client()
        if not self.active_path.exists():
            return None
        name = self.active_path.read_text(encoding="utf-8").strip()
        return client.get_collection(name=name, embedding_function=None)

    def stats(self):
        with self.lock:
            collection = self.active_collection()
            if collection is None:
                docs, chunks = 0, 0
            else:
                chunks = collection.count()
                records = collection.get(include=["metadatas"])
                docs = len({m["source"] for m in records["metadatas"]})
            return StatsResponse(document_count=docs, chunk_count=chunks,
                                 embedding_model=rag.EMBED_MODEL, model=rag.OLLAMA_MODEL)

    def ingest(self):
        with self.lock:
            chunks = rag.load_chunks(self.docs_path)
            collection = rag.ingest(self.client(), self.embedding_model(), chunks)
            self.db_path.mkdir(parents=True, exist_ok=True)
            temporary = self.active_path.with_suffix(".tmp")
            temporary.write_text(collection.name, encoding="utf-8")
            (self.db_path / f"{collection.name}.embedding_model.txt").write_text(rag.EMBED_MODEL, encoding="utf-8")
            temporary.replace(self.active_path)
            return IngestResponse(**self.stats().model_dump())

    def check_chroma(self):
        with self.lock:
            self.client().heartbeat()
            collection = self.active_collection()
            if collection is not None:
                collection.count()

    def check_ollama(self):
        rag.check_ollama(self.http)

    def ask(self, query):
        logger.debug("RAG request: n_results=%s, max_distance=%s", query.n_results, query.max_distance)
        with self.lock:
            collection = self.active_collection()
            if collection is None or collection.count() == 0:
                return AskResponse(answer="No documents ingested. Call POST /ingest first.",
                                   sources=[], confidence="low", chunks_retrieved=0, model=rag.OLLAMA_MODEL)
            # Older Module 8 indexes used the fixed MiniLM embedding model.
            # The stored active collection is tagged on ingestion in this version.
            marker = self.db_path / f"{collection.name}.embedding_model.txt"
            indexed_model = marker.read_text(encoding="utf-8").strip() if marker.exists() else "all-MiniLM-L6-v2"
            if indexed_model != rag.EMBED_MODEL:
                return AskResponse(answer="Embedding model changed. Call POST /ingest to rebuild the index before searching.",
                                   sources=[], confidence="low", chunks_retrieved=0, model=rag.OLLAMA_MODEL)
            self.check_ollama()
            candidates = rag.retrieve(collection, self.embedding_model(), query.question, query.n_results)
            accepted = rag.filter_chunks(candidates, query.max_distance)
        if not accepted:
            return AskResponse(answer=rag.REFUSAL, sources=[], confidence="low",
                               chunks_retrieved=0, model=rag.OLLAMA_MODEL)
        answer = rag.generate(self.http, query.question, accepted)
        return AskResponse(answer=answer,
                           sources=[Source(label=f"S{i}", source_file=c["source"],
                                           chunk_index=c["chunk_index"], text=c["text"],
                                           distance=c["distance"])
                                    for i, c in enumerate(accepted, 1)],
                           confidence=rag.confidence_level(accepted[0]["distance"]),
                           chunks_retrieved=len(accepted), model=rag.OLLAMA_MODEL,
                           warnings=rag.validate_response(answer, accepted))


def create_app(service=None):
    service = service if service is not None else RAGService()
    api = FastAPI(title="Course Notes RAG API", version="1.0.0",
                  description="Local document retrieval and grounded answers. Confidence measures retrieval strength, not factual accuracy.")
    api.add_middleware(CORSMiddleware,
                       allow_origins=["http://localhost:8501", "http://127.0.0.1:8501",
                                      "http://localhost:3000", "http://127.0.0.1:3000"],
                       allow_credentials=False,
                       allow_methods=["GET", "POST"], allow_headers=["Content-Type", "Authorization"])
    api.state.rag = service

    @api.get("/", response_model=RootResponse)
    def root():
        return RootResponse(message="Configurable RAG API is running in Docker Compose")

    @api.post("/ask", response_model=AskResponse, responses={503: {"model": ErrorResponse}})
    def ask(query: AskRequest):
        try:
            return service.ask(query)
        except httpx.HTTPError as exc:
            logger.warning("Ollama request failed: %s", type(exc).__name__)
            raise HTTPException(503, "Ollama unavailable. Start Ollama and check the local model.") from exc
        except Exception as exc:
            logger.exception("Ask dependency failed")
            raise HTTPException(503, "RAG dependency unavailable. Check Ollama, the model, and ChromaDB.") from exc

    @api.post("/ingest", response_model=IngestResponse,
              responses={400: {"model": ErrorResponse}, 503: {"model": ErrorResponse}})
    def ingest():
        try:
            return service.ingest()
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(400, "No usable documents, or a paragraph is too long. Check docs/.") from exc
        except Exception as exc:
            logger.exception("Ingestion dependency failed")
            raise HTTPException(503, "Ingestion unavailable. Check the embedding model and ChromaDB.") from exc

    @api.get("/stats", response_model=StatsResponse, responses={503: {"model": ErrorResponse}})
    def stats():
        try:
            return service.stats()
        except Exception as exc:
            logger.exception("Stats dependency failed")
            raise HTTPException(503, "ChromaDB unavailable.") from exc

    @api.get("/health", response_model=HealthResponse, responses={503: {"model": HealthResponse}})
    def health(response: Response):
        details = []
        try:
            service.check_chroma()
            chroma = "up"
        except Exception:
            logger.exception("ChromaDB health check failed")
            chroma = "down"
            details.append("ChromaDB is unavailable.")
        try:
            service.check_ollama()
            ollama = "connected"
        except Exception:
            logger.warning("Ollama or configured model unavailable")
            ollama = "down"
            details.append("Ollama is unavailable or the configured model is missing.")
        status = "ok" if chroma == "up" and ollama == "connected" else "degraded"
        if status == "degraded":
            response.status_code = 503
        return HealthResponse(status=status, chromadb=chroma, ollama=ollama,
                              model=rag.OLLAMA_MODEL, details=details)

    return api


app = create_app()
# Layer caching experiment
