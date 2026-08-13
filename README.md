# Exam Buddy - RAG Study Assistant

Exam Buddy is a FastAPI + Streamlit application that ingests study documents and answers questions using retrieval-augmented generation (RAG) with Ollama and ChromaDB.

This project supports:
- Document ingestion with validation and deduplication (SHA-256)
- Text extraction from PDF, DOCX, PPTX, PNG, JPG (with OCR fallback)
- Hybrid retrieval (BM25 + semantic vectors)
- Study chat, quiz generation, and study guide generation

## Architecture

```mermaid
flowchart TD
    A[Upload document] --> B[Validate file and hash]
    B --> C{Duplicate?}
    C -- Yes --> D[Reuse existing doc_id]
    C -- No --> E[Extract text / OCR]
    E --> F[Normalize text]
    F --> G[Chunk pages]
    G --> H[Generate embeddings]
    H --> I[Store in ChromaDB]
    J[User query] --> K[Hybrid retrieval]
    K --> L[Prompt builder]
    L --> M[LLM answer]
    M --> N[Confidence scoring + citations]
```

## Tech Stack

- Backend: FastAPI, Uvicorn, Pydantic v2
- Frontend: Streamlit
- Vector store: ChromaDB
- Retrieval: rank-bm25 + embedding similarity
- Models: Ollama (`qwen2.5-coder:7b`, `nomic-embed-text`)
- OCR: pytesseract + OpenCV + deskew
- Tests: pytest, pytest-asyncio, httpx

## Project Structure

- `app/main.py`: FastAPI app, middleware, lifespan, health endpoint
- `app/routers/`: API routes (`ingest`, `query`, `study`)
- `app/services/`: extraction, chunking, embeddings, retrieval, LLM, OCR
- `app/utils/job_queue.py`: background async queue
- `frontend/streamlit_app.py`: Streamlit UI
- `tests/`: unit/integration tests

## Local Setup (Windows)

1. Create and activate virtual environment.
2. Install Python dependencies.
3. Install Tesseract OCR binary and ensure it is on PATH.
4. Start Ollama and pull models.
5. Configure environment variables.
6. Run backend and frontend.

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
ollama serve
ollama pull qwen2.5-coder:7b
ollama pull nomic-embed-text:latest
copy .env.example .env
```

Backend:

```powershell
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Frontend:

```powershell
streamlit run frontend/streamlit_app.py
```

Or use:

```powershell
run_app.bat
```

## Environment Variables

Use `.env.example` as the template.

Core production-related settings:
- `API_KEY`: if set, protected endpoints require `X-API-Key`
- `CORS_ALLOW_ORIGINS`: comma-separated list, for example `https://app.example.com`
- `OLLAMA_BASE_URL`
- `OLLAMA_LLM_MODEL`
- `OLLAMA_EMBED_MODEL`
- `MAX_FILE_SIZE_MB`
- `MAX_QUEUE_SIZE`

Frontend variables (optional):
- `EXAM_BUDDY_API_BASE` (default: `http://localhost:8000/api/v1`)
- `EXAM_BUDDY_API_KEY` (sent as `X-API-Key`)

## API Endpoints

- `POST /api/v1/ingest`: upload and ingest document
- `POST /api/v1/query`: synchronous question-answering
- `POST /api/v1/query/async`: queue async query (requires API key when enabled)
- `GET /api/v1/query/jobs/{job_id}`: poll async query status
- `GET /api/v1/query/documents`: list ingested documents
- `DELETE /api/v1/query/documents/{doc_id}`: delete a document (requires API key when enabled)
- `POST /api/v1/study/quiz`: generate quiz (requires API key when enabled)
- `POST /api/v1/study/guide`: generate study guide (requires API key when enabled)
- `GET /health`: liveness + runtime config summary

## Test Status

Run:

```powershell
pytest -q
```

Current repository test suite passes locally.

## Production Readiness Checklist

Before deployment:
- Set a strong `API_KEY`
- Set explicit `CORS_ALLOW_ORIGINS` (no wildcard)
- Run behind a reverse proxy (Nginx/Caddy) with TLS
- Keep Ollama reachable only from trusted network
- Enable centralized logs and monitoring
- Backup `chroma_db` persistence volume
- Configure process manager/service restart policy
- Add CI pipeline for tests on every push

## Git Push Checklist (Today)

```powershell
git status
git add .
git commit -m "Production hardening: auth, CORS, queue shutdown, README updates"
git push origin <your-branch>
```

If you are pushing to `main`, replace `<your-branch>` with `main`.
