# CourseAtlas | Containerized RAG Assistant
Coding Temple Module 8 | Oscar Nunez Jr.

[![RAG Application CI](https://github.com/onunezjr45/module-08-courseatlas-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/onunezjr45/module-08-courseatlas-rag/actions/workflows/ci.yml)

A local question-answering application with three Docker Compose services:
Streamlit (frontend), FastAPI (backend), and Ollama (LLM). ChromaDB runs
embedded inside the backend and stores persistent document vectors.
The backend is the previously verified Configurable RAG Application.

## Architecture

    Browser -> localhost:8501 -> Streamlit frontend
                    |                 |
                    |          http://backend:8000
                    |                 |
                    |             FastAPI backend
                    |              /            \
                    |         ChromaDB        http://ollama:11434
                    |         (volume)              |
                    |                            Ollama LLM

Host port mappings: Streamlit 8501, FastAPI 8000, Ollama 11435 (container 11434).
All host bindings are loopback-only, suitable for local development.
Ollama uses port 11435 on Windows to avoid conflicting with the standalone
Windows Ollama service. The Compose service hostname remains ollama:11434.
Frontend uses API_URL=http://backend:8000. It calls FastAPI from the Streamlit
server, so no cross-origin browser request is needed.

Named volumes: chroma_data, ollama_data, hf_cache. This exercise deliberately
uses the same Compose project name (multi-service-rag) as the previous two
exercises to reuse the existing index, embedding cache and Ollama model.
Do not launch older Compose folders simultaneously; they manage the same project.

## Setup and start (Windows)

Clone this repository or extract the source archive. Start Docker Desktop.
If another Streamlit app already occupies port 8501, stop that app first.
Do not delete existing volumes. Copy .env.example to .env for a fresh checkout.
No credentials are required for local development; never commit real secrets.

PowerShell:
```powershell
git clone https://github.com/onunezjr45/module-08-courseatlas-rag.git
cd module-08-courseatlas-rag
Copy-Item .env.example .env
docker compose config
docker compose up --build -d
docker compose ps
```

Docker builds the frontend and the unchanged backend. The model volume and
embedding cache can be reused from the prior exercises. First-time setup
may require several minutes and additional disk space.
On a clean install, pull the model after the containers start:
```powershell
docker compose exec ollama ollama pull llama3.2:1b
docker compose exec ollama ollama list
```

Backend health can be degraded while the model is absent. Frontend depends
on backend container startup rather than model readiness, so the UI can tell
the user what's wrong and allow a refresh. The backend checks model readiness
in /health. Once the model and documents are provisioned, subsequent starts
are one command: docker compose up -d. Fresh initialization is manual in this
exercise (as required); automatic model pulling is a future enhancement.

## Verify the full user flow

1. Open http://localhost:8501 in your browser.
2. Check sidebar status. If needed, use Refresh status after the model pull.
3. Click **Re-index Documents**. Wait for the success message with document and
   chunk counts. Expected: six documents and 18 chunks. Unchanged content may
   reuse stored vectors; the existing ingestion path detects corpus/model changes
   and creates a new index as needed.
4. Ask: **Which Python library validates request body fields in FastAPI?**
5. The assistant should identify Pydantic, provide a retrieval confidence label,
   and display expandable retrieved sources (including 04_fastapi.txt).
   Expand S1 and verify that it actually supports the answer. Small local LLMs
   sometimes omit numbered inline citations; the UI displays the backend warning
   instead of inventing citations. Confidence is retrieval strength, not proof
   of factual accuracy.
6. Try an out-of-scope question such as "What is the capital of Argentina?"
   A refusal is preferred; inspect the returned sources and warnings.
7. Verify both backend health and the three running containers:

```powershell
curl.exe -i http://localhost:8000/health
curl.exe http://localhost:8000/stats
docker compose ps
```

Expected: health HTTP 200, chromadb up, ollama connected, llama3.2:1b.
Frontend container health checks its own Streamlit health route. The sidebar
independently checks whether its requests to the backend succeed.

## UI behavior

The UI retains the displayed chat messages across Streamlit reruns in the
browser session. Each question is sent independently to the RAG API; history
is not sent as conversational context. Chat history is not durable across
frontend restarts. The frontend does not perform retrieval, fabricate
citations, or claim generated confidence is a probability. API errors,
missing model state, timeouts and no-index conditions are shown to the user.
The frontend sends only the question, leaving retrieval defaults configurable
through backend Settings and .env. It uses httpx (the existing backend's
HTTP library) rather than requiring requests. No streaming is implemented
in this exercise; the UI displays a spinner while waiting for the complete
structured answer.

## Management and troubleshooting

- docker compose logs frontend
- docker compose logs backend
- docker compose logs ollama
- docker compose down (preserves named volumes)
- docker compose up -d (restart the saved stack)

Do not use down -v unless you deliberately want to delete the stored models,
embeddings and cache. If startup or response generation is slow, close other
AI workloads and leave the Windows Ollama model unloaded. Keep the small
llama3.2:1b model and CPU inference. If port 8501 is occupied, stop the
previous local Streamlit process. If the frontend is reachable but sidebar
reports backend unavailable, check docker compose ps and backend logs.

## Tests

After building:
```powershell
docker compose exec backend python -m unittest -v test_api test_config
docker compose exec frontend python -m unittest -v test_frontend
```

### Continuous integration

The workflow at `.github/workflows/ci.yml` runs on pushes to main, pull
requests targeting main, and manual dispatch. Two independent jobs:

- **test:** Python 3.11, pytest, 21 backend checks (including root, health,
  and stats contract checks) and 10 frontend HTTP-adapter checks.
- **docker:** validate Compose, build both Docker images, inspect image IDs,
  and run the existing unit tests inside both images.

The fast test job installs the lightweight test dependency list; the Docker
job installs and verifies the complete runtime dependencies. Tests mock
Ollama and ChromaDB rather than needing a live model or an embedding download.
CI verifies buildability and API contracts, not end-to-end model accuracy.

To run the test job locally from the repository root:

```powershell
python -m pip install -r requirements-ci.txt
cd backend
python -m pytest -v --tb=short --import-mode=importlib tests/test_api.py test_api.py test_config.py
cd ../frontend
python -m pytest -v --tb=short test_frontend.py
cd ..
```

Prior local verification: all 28 existing unittest tests passed, as did
direct invocation of the three new endpoint tests. The Actions tab is the
source of truth for hosted CI status.

## Verified three-service deployment — December 26, 2026 (Houston)

Results from the earlier live Windows deployment of this application.
CI now adds automated regression and image-build checks.

| Check | Observed result |
|---|---|
| Compose config | Three services with dedicated internal DNS, volumes and loopback ports |
| Build | 25/25 steps finished in 36.6 seconds; image status 36.8 seconds |
| Backend build cache | Dependency and source layers reused |
| All three containers | Healthy, confirmed in docker compose ps |
| Ollama model | llama3.2:1b, 1.3 GB; existing volume reused |
| Backend health | HTTP 200: status ok, chromadb up, ollama connected |
| Streamlit re-index | POST /ingest HTTP 200 twice; reused 18 indexed paragraphs |
| Streamlit chat | Two POST /ask HTTP 200 responses in backend logs |
| Insufficient retrieval test | "What is LLM?" returned fallback, low confidence, zero chunks |
| Grounded test | Pydantic answer, inline citation [S1], high retrieval confidence |
| Source display | Two sources; best cosine distance 0.2331 (04_fastapi.txt) |
| Offline tests | 28/28 (18 backend, 10 frontend adapter, mocked dependencies) |

## Limitations

Local-development deployment only; no authentication or rate limiting is provided. Retrieval confidence is not a guarantee that the generated answer is correct. First-time model initialization requires a pull, and small local models may omit citations. Review source text before relying on answers.
