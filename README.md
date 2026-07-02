# DocQA-RAG

A production-style **Retrieval-Augmented Generation (RAG)** backend for question-answering over internal documents — built with **LangChain**, **FastAPI**, and a vector database, with real backend infrastructure (auth, caching, rate limiting, async ingestion) wrapped around the ML core.

This project is designed to demonstrate both **applied GenAI/ML engineering** and **backend systems design**: the two skills most relevant to quant-tech firms building infra around LLMs.

---

## Problem Statement

Organizations sit on large volumes of unstructured internal documents (PDFs, wikis, reports) that are hard to search with keyword tools. This project builds a system that lets users **ask natural-language questions and get grounded answers with citations**, backed by a document corpus — instead of relying on an LLM's raw (and potentially hallucinated) knowledge.

---

## Architecture

```
                     ┌─────────────────┐
                     │   Client (API)   │
                     └────────┬─────────┘
                              │ HTTPS
                     ┌────────▼─────────┐
                     │   FastAPI Layer   │
                     │  (auth, rate      │
                     │   limiting)       │
                     └────────┬─────────┘
                              │
              ┌───────────────┼───────────────┐
              │               │               │
      ┌───────▼──────┐ ┌──────▼──────┐ ┌──────▼──────┐
      │ Cache (Redis) │ │ RAG Chain    │ │ Async Job    │
      │ query→answer  │ │ (LangChain)  │ │ Queue        │
      └───────────────┘ └──────┬──────┘ │ (ingestion)  │
                                │        └──────┬──────┘
                        ┌───────▼───────┐       │
                        │ Vector Store   │◄──────┘
                        │ (Chroma/FAISS) │
                        └───────┬───────┘
                                │
                        ┌───────▼───────┐
                        │  Embeddings    │
                        │  Model         │
                        └───────────────┘
```

**Flow:**
1. Documents are ingested asynchronously → chunked → embedded → stored in a vector DB.
2. A user query hits the FastAPI layer → passes auth + rate limiting.
3. Cache is checked first (semantic or exact-match cache) to avoid redundant LLM calls.
4. On a cache miss, the RAG chain retrieves top-k relevant chunks and generates a grounded answer with source citations.
5. Response (and its cache entry) is returned to the user.

---

## Tech Stack

| Layer | Technology |
|---|---|
| Orchestration | LangChain |
| LLM | Configurable (OpenAI / local via Ollama) |
| Vector Store | ChromaDB (swappable for FAISS/Pinecone) |
| Embeddings | Sentence-Transformers / OpenAI Embeddings |
| Backend API | FastAPI |
| Auth | JWT (OAuth2 password flow) |
| Caching | Redis |
| Rate Limiting | Token bucket (Redis-backed) |
| Async Jobs | FastAPI BackgroundTasks / Celery (stretch goal) |
| Containerization | Docker + docker-compose |
| Testing | Pytest |

---

## Key Backend Engineering Concepts Demonstrated

- **API design**: RESTful endpoints, request/response validation via Pydantic
- **Auth & security**: JWT token issuance/verification, password hashing
- **Rate limiting**: Token bucket algorithm to prevent abuse
- **Caching strategy**: Cache-aside pattern with TTL, cache key design for LLM queries
- **Async processing**: Non-blocking document ingestion pipeline
- **Vector search fundamentals**: Approximate nearest neighbor search, chunking strategy tradeoffs
- **Observability**: Structured logging, request tracing
- **Containerization & deployment**: Multi-service orchestration via Docker Compose

---

## Project Structure

```
docqa-rag/
├── README.md
├── requirements.txt
├── .env.example
├── config.py
├── main.py
├── auth.py
├── caching.py
├── rate_limiter.py
├── ingestion/
│   ├── __init__.py
│   ├── loader.py
│   └── chunker.py
├── vectorstore/
│   ├── __init__.py
│   └── store.py
├── rag/
│   ├── __init__.py
│   └── chain.py
├── models/
│   ├── __init__.py
│   └── schemas.py
├── tests/
│   └── test_rag.py
├── Dockerfile
└── docker-compose.yml
```

---

## Getting Started

```bash
# Clone and set up environment
git clone <your-repo-url>
cd docqa-rag
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# Set environment variables
cp .env.example .env
# Fill in OPENAI_API_KEY, REDIS_URL, etc.

# Run with Docker (recommended — spins up Redis + app)
docker-compose up --build

# Or run locally
uvicorn main:app --reload
```

---

## API Endpoints (planned)

| Method | Endpoint | Description |
|---|---|---|
| POST | `/auth/token` | Obtain JWT access token |
| POST | `/documents/upload` | Upload a document for ingestion (async) |
| GET | `/documents/{id}/status` | Check ingestion status |
| POST | `/query` | Ask a question, get a grounded answer with citations |
| GET | `/health` | Health check |

---

## Roadmap

- [ ] Core ingestion + chunking pipeline
- [ ] Vector store integration
- [ ] LangChain RAG chain with citation support
- [ ] FastAPI endpoints + Pydantic schemas
- [ ] JWT auth
- [ ] Redis caching layer
- [ ] Token bucket rate limiter
- [ ] Dockerize
- [ ] Load testing + latency benchmarking
- [ ] (Stretch) Semantic caching instead of exact-match
- [ ] (Stretch) Streaming responses via SSE

---

## Why This Project

This project was built to demonstrate the intersection of **applied NLP/GenAI** and **backend systems engineering** — designing not just a working RAG pipeline, but the infrastructure (auth, caching, rate limiting, async processing) needed to make it production-viable.