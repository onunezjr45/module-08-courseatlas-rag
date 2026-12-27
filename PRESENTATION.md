# CourseAtlas — five-minute Module 8 presentation

Oscar Nunez Jr. | Coding Temple | Containerized RAG Assistant

**Before recording:** Start Docker Desktop, copy .env.example to .env if necessary, build the images, wait for the model, and re-index the updated corpus. Run python smoke_test.py and save the actual results. Leave the named volumes intact. Have the browser at localhost:8501, PowerShell, and docker-compose.yml open. Do not claim tests or live results you have not observed.

| Time | What to show | What to say |
|---|---|---|
| 0:00–1:00 | Run `docker compose up -d`, then `docker compose ps`. | “CourseAtlas is a local AI study assistant. Docker Compose starts my Streamlit frontend, FastAPI backend, and Ollama model service. ChromaDB and the downloaded model persist in named volumes. I can use the same container configuration across development machines.” |
| 1:00–2:00 | Open Streamlit; ask “Which Python library validates request body fields in FastAPI?” Expand a source. Then ask “What HTTP status code can FastAPI return for an invalid request body?” | “The backend embeds each question, retrieves related course passages and sends those passages to Ollama. The answer includes source references and a retrieval confidence indicator. I can inspect the exact evidence. These follow-up questions are independently retrieved rather than using conversational memory.” |
| 2:00–3:00 | Show docker-compose.yml: services, environment, ports, volumes. | “The frontend connects to backend:8000; FastAPI connects to ollama:11434. ChromaDB is embedded in the backend. Local host ports expose the UI and API; service names resolve inside the Docker network. Model and vector storage survive container recreation.” |
| 3:00–4:00 | Ask a completely unrelated question, e.g. “What is the capital of Argentina?” Review the result. Show threshold and fallback logic in rag.py, or run the strict-threshold smoke test. | “A cosine-distance threshold keeps loosely related chunks out of the prompt. When there is no accepted context the backend refuses rather than sending irrelevant material to the model. A citation warning flags missing or invalid source labels. Confidence is retrieval strength, not a guarantee of truth.” |
| 4:00–5:00 | Show GitHub Actions and README. | “I separated ingestion and retrieval from API and UI, validated settings, handled service errors, and added tests and Docker build verification in CI. Next I would expand the labeled evaluation set, tune thresholds, and improve support for conversational context and citation verification. For public deployment I would add authentication, access controls and rate limiting.” |

**Key technical facts:** 18 documents; 4,920 words (approximately 12.3 pages at 400 words/page); 85 paragraph chunks; all-MiniLM-L6-v2 embeddings; llama3.2:1b. The earlier six-document stack was verified live. Confirm the expanded corpus and current deployment on your own machine before the presentation.
