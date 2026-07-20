import os
import shutil

TEST_DIR = os.path.join(os.path.dirname(__file__), "_tmp_test_data")
os.makedirs(TEST_DIR, exist_ok=True)

# Force offline, CI-safe providers and isolated storage BEFORE importing the app
os.environ["EMBEDDING_PROVIDER"] = "tfidf"
os.environ["LLM_PROVIDER"] = "none"
os.environ["DATABASE_URL"] = f"sqlite:///{TEST_DIR}/test.db"
os.environ["INDEX_PATH"] = f"{TEST_DIR}/faiss.index"
os.environ["META_PATH"] = f"{TEST_DIR}/faiss_meta.json"

from fastapi.testclient import TestClient  # noqa: E402

from app.database import init_db  # noqa: E402
from app.main import app  # noqa: E402

init_db()
client = TestClient(app)


def test_health():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_ingest_tags_and_indexes_record():
    payload = {
        "equipment_id": "TEST-001",
        "equipment_type": "Circuit Breaker",
        "location": "Test Hall",
        "description": "Breaker overheating detected near busbar connection during peak load.",
        "status": "under_maintenance",
    }
    resp = client.post("/equipment", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["equipment_id"] == "TEST-001"
    assert data["ai_category"] in ["Electrical", "Mechanical", "Software/Control", "Safety", "Other"]
    assert data["ai_severity"] in ["low", "medium", "high", "critical"]
    assert isinstance(data["ai_tags"], list) and len(data["ai_tags"]) > 0


def test_semantic_search_finds_relevant_record():
    search_resp = client.post("/search", json={"query": "overheating busbar", "top_k": 3})
    assert search_resp.status_code == 200
    results = search_resp.json()
    assert len(results) >= 1
    assert any(r["record"]["equipment_id"] == "TEST-001" for r in results)


def test_ask_returns_grounded_extractive_answer_without_llm_provider():
    resp = client.post("/ask", json={"question": "Which equipment is overheating?", "top_k": 3})
    assert resp.status_code == 200
    data = resp.json()
    assert "answer" in data
    assert len(data["sources"]) >= 1
    assert "TEST-001" in data["answer"]


def teardown_module(module):
    shutil.rmtree(TEST_DIR, ignore_errors=True)
