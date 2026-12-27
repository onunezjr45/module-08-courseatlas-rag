# CourseAtlas | Containerized RAG Assistant
Coding Temple Module 8 | Oscar Nunez Jr.

[![RAG Application CI](https://github.com/onunezjr45/module-08-courseatlas-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/onunezjr45/module-08-courseatlas-rag/actions/workflows/ci.yml)

A local question-answering application with three Docker Compose services:
Streamlit (frontend), FastAPI (backend), and Ollama (LLM). ChromaDB runs
embedded inside the backend and stores persistent document vectors.
The backend builds on the previously verified Configurable RAG Application. The final corpus expands the earlier six-file exercise.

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

Docker builds the frontend and backend. The model volume and
embedding cache can be reused from the prior exercises. First-time setup
may require several minutes and additional disk space.
On a clean install, Ollama now attempts to pull the configured model automatically. Follow its logs and wait for the download to finish. If provisioning fails, retry manually:
```powershell
docker compose exec ollama ollama pull llama3.2:1b
docker compose exec ollama ollama list
```

Backend health can be degraded while the model is absent. Frontend depends
on backend container startup rather than model readiness, so the UI can tell
the user what's wrong and allow a refresh. The backend checks model readiness
in /health. Once the model and documents are provisioned, subsequent starts
are one command: docker compose up -d. On the first run, click Re-index Documents to populate the database after model readiness. Automatic model provisioning is a new addition; verify it on your local machine (the previous deployment used a manual pull).

## Verify the full user flow

1. Open http://localhost:8501 in your browser.
2. Check sidebar status. If needed, use Refresh status after the model pull.
3. Click **Re-index Documents**. Wait for the success message with document and
   chunk counts. Expected: 18 documents and 85 chunks. Unchanged content may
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

## Corpus and rubric coverage

The expanded corpus consists of 18 original study-note text files: the six
baseline RAG notes, ten adapted from the earlier Module 7 notes, and two
new notes on local RAG and Docker/CI. There are 4,920 whitespace-separated
words (approximately 12.3 pages at 400 words per page) and 85 paragraph
chunks. The corpus checks verify file count, minimum 4,000 words, unique
chunk IDs, source metadata, and fingerprint changes. Ingestion checks the
embedding model's token limit rather than silently truncating paragraphs.

| Rubric category | Implementation |
|---|---|
| Document ingestion (15) | backend/docs, paragraph splitting, cosine ChromaDB storage, POST /ingest |
| RAG pipeline (25) | backend/rag.py, Ollama chat, structured sources, distance threshold, refusal, citation warnings |
| Streamlit UI (15) | frontend/app.py: chat history, source expanders, health, count, re-index |
| Docker (25) | Three services, two Dockerfiles, named volumes, .env settings and health checks |
| Documentation and quality (20) | README, .env.example, automated tests, CI, presentation guide |

### Final live verification

The earlier six-document stack was tested on Windows (see evidence below).
The expanded 18-document corpus and automatic model initialization have not
yet been live-tested on the user's Docker Desktop. After updating the
repository, run the following from its root:

```powershell
docker compose up --build -d
docker compose logs --tail 30 ollama
docker compose ps
python smoke_test.py
```

The smoke test exercises real health, ingestion, stats, an in-scope question
and a strict-threshold refusal. It does not test the Streamlit UI or guarantee
factuality. Confirm the UI and verify the model's citations manually. See
[PRESENTATION.md](PRESENTATION.md) for the five-minute demonstration.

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
docker compose exec backend python -m unittest -v test_api test_config test_corpus
docker compose exec frontend python -m unittest -v test_frontend
```

### Continuous integration

The workflow at `.github/workflows/ci.yml` runs on pushes to main, pull
requests targeting main, and manual dispatch. Two independent jobs:

- **test:** Python 3.11, pytest, 24 backend checks (including root, health,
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
python -m pytest -v --tb=short --import-mode=importlib tests/test_api.py test_api.py test_config.py test_corpus.py
cd ../frontend
python -m pytest -v --tb=short test_frontend.py
cd ..
```

Final corpus offline verification: 21 backend unittest tests and 10 frontend adapter tests. Three additional endpoint contract tests run under pytest in CI. The Actions tab is the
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

Local-development deployment only; no authentication or rate limiting is provided. Retrieval confidence is not a guarantee that the generated answer is correct. First-time model initialization requires a network download, and small local models may omit citations. Review source text before relying on answers.
