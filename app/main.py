"""
FastAPI service exposing the AI-driven data understanding layer as REST
endpoints: semantic search, RAG-style natural-language Q&A, and ingestion
of new records (auto-tagged and auto-indexed on write).
"""
from contextlib import asynccontextmanager
from typing import List

from fastapi import Depends, FastAPI, HTTPException
from sqlalchemy.orm import Session

from app.config import get_settings
from app.database import get_db, init_db
from app.embeddings import VectorIndex, get_embedder
from app.llm_client import get_llm_client
from app.models import EquipmentLog
from app.schemas import AskRequest, AskResponse, EquipmentIn, EquipmentOut, SearchRequest, SearchResult
from app.tagging import ai_tag_record


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield


app = FastAPI(title="Enterprise Equipment RAG API", version="1.0.0", lifespan=lifespan)

settings = get_settings()
_embedder = None
_index = None


def embedder():
    global _embedder
    if _embedder is None:
        _embedder = get_embedder()
    return _embedder


def vector_index(dim: int):
    global _index
    if _index is None:
        _index = VectorIndex.load(dim, settings.index_path, settings.meta_path)
    return _index


@app.get("/health")
def health():
    return {"status": "ok"}


def record_text(record: EquipmentLog) -> str:
    return f"[{record.equipment_type}] {record.description} (location: {record.location}, status: {record.status})"


@app.post("/equipment", response_model=EquipmentOut)
def ingest_equipment(payload: EquipmentIn, db: Session = Depends(get_db)):
    """Ingest a new record: persist it, AI-tag it, embed it, and add it to the live index."""
    record = EquipmentLog(**payload.model_dump())
    tag_result = ai_tag_record(record.equipment_type, record.description)
    record.ai_tags = tag_result.get("tags")
    record.ai_category = tag_result.get("category")
    record.ai_severity = tag_result.get("severity")
    db.add(record)
    db.commit()
    db.refresh(record)

    emb = embedder()
    vec = emb.embed([record_text(record)])
    idx = vector_index(vec.shape[1])
    idx.add(vec, [record.id])
    idx.save()
    record.embedded = 1
    db.commit()

    return record


@app.post("/search", response_model=List[SearchResult])
def semantic_search(payload: SearchRequest, db: Session = Depends(get_db)):
    emb = embedder()
    query_vec = emb.embed([payload.query])
    idx = vector_index(query_vec.shape[1])
    hits = idx.search(query_vec, payload.top_k or settings.top_k_default)
    results = []
    for record_id, score in hits:
        record = db.get(EquipmentLog, record_id)
        if record:
            results.append(SearchResult(record=record, score=score))
    return results


@app.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest, db: Session = Depends(get_db)):
    """RAG endpoint: retrieve relevant records, then generate a natural-language
    answer grounded in them via the configured LLM provider (falls back to an
    extractive summary when no LLM provider is configured)."""
    emb = embedder()
    query_vec = emb.embed([payload.question])
    idx = vector_index(query_vec.shape[1])
    hits = idx.search(query_vec, payload.top_k or settings.top_k_default)

    sources = []
    context_lines = []
    for record_id, score in hits:
        record = db.get(EquipmentLog, record_id)
        if record:
            sources.append(record)
            context_lines.append(f"- ({record.equipment_id}) {record.description}")

    if not sources:
        raise HTTPException(status_code=404, detail="No relevant records found. Has the index been built?")

    context = "\n".join(context_lines)
    client = get_llm_client()

    if client is not None:
        prompt = (
            "Answer the question using ONLY the equipment log context below. "
            "Be concise and cite equipment IDs.\n\n"
            f"Context:\n{context}\n\nQuestion: {payload.question}\nAnswer:"
        )
        answer = client.complete(prompt, max_tokens=300, temperature=0.1)
    else:
        answer = f"[Extractive fallback - no LLM provider configured] Found {len(sources)} relevant record(s):\n{context}"

    return AskResponse(answer=answer, sources=sources)
