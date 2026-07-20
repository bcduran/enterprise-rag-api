# Enterprise Equipment RAG API

An AI-driven data understanding layer for energy-infrastructure maintenance records: it turns a conventional SQL repository into an AI-accessible knowledge layer with semantic search, natural-language querying, and pluggable LLM providers.

The dataset is a synthetic maintenance log for switchgear, circuit breakers, transformers, and PLCs — typical assets in a substation / energy-infrastructure environment.

## What it does

| Capability | Where it's implemented |
|---|---|
| AI-driven data understanding layer — tagging, classifying, enriching DB records | `app/tagging.py`, `scripts/ingest_and_tag.py` |
| Turns a SQL repository into an AI-accessible knowledge layer | `app/embeddings.py` + `scripts/build_index.py` (vector index built directly from SQL rows) |
| Vector search / semantic search | FAISS-backed `VectorIndex` in `app/embeddings.py` |
| RESTful API / backend microservice | `app/main.py` (FastAPI) |
| Pluggable OpenAI / Azure OpenAI / Hugging Face integration | `app/llm_client.py`, `app/embeddings.py` — provider abstraction, swappable via env vars |
| Retrieval-augmented natural-language Q&A | `/ask` RAG endpoint in `app/main.py` |
| Containerized deployment, Kubernetes-ready, CI/CD | `docker/`, `docker-compose.yml`, `k8s/`, `.github/workflows/ci.yml` |
| Automated functional testing | `tests/test_api.py` |

## Architecture

```
SQL DB (SQLAlchemy) --> AI tagging/classification (app/tagging.py)
        |                        |
        v                        v
  structured records      ai_tags / ai_category / ai_severity
        |
        v
  Embedding provider (TF-IDF / OpenAI / HF) --> FAISS vector index
        |
        v
  FastAPI: /search (semantic search) · /ask (RAG Q&A) · /equipment (ingest)
```

## Quickstart

```bash
pip install -r requirements.txt
python data/seed_data.py          # load synthetic equipment logs into SQLite
python scripts/ingest_and_tag.py  # AI-tag/classify/enrich every record
python scripts/build_index.py     # embed records and build the FAISS index
uvicorn app.main:app --reload
```

Then:

```bash
curl -X POST localhost:8000/search -H "Content-Type: application/json" \
  -d '{"query": "overheating switchgear", "top_k": 3}'

curl -X POST localhost:8000/ask -H "Content-Type: application/json" \
  -d '{"question": "Which equipment needs urgent maintenance?"}'
```

## Running with Docker

```bash
docker compose up --build
```

## Deploying to Kubernetes

Manifests in `k8s/` deploy the container with health probes and resource limits:

```bash
kubectl apply -f k8s/deployment.yaml -f k8s/service.yaml
```

## Enabling real LLM providers

By default the service runs fully offline (TF-IDF embeddings, extractive `/ask` fallback), so it's CI-safe with no API keys. To use real models, copy `.env.example` to `.env` and set:

```
EMBEDDING_PROVIDER=openai   # or huggingface
LLM_PROVIDER=openai         # or azure_openai
OPENAI_API_KEY=sk-...
```

No code changes required — the provider abstraction in `app/llm_client.py` / `app/embeddings.py` swaps the backend at runtime.

## Tests & CI

```bash
pytest -v
```

`.github/workflows/ci.yml` seeds the data, runs the tagging + indexing pipeline, and runs the test suite on every push to `main`.

## Tech stack

Python · FastAPI · SQLAlchemy · FAISS · scikit-learn · OpenAI / Azure OpenAI SDK · Docker · Kubernetes · GitHub Actions
