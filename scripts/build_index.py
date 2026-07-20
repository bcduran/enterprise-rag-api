"""
Batch job: reads every equipment log from the database, embeds it, and
(re)builds the FAISS index. In production this would run as a scheduled
job or be triggered by a change-data-capture event on the source table.
"""
from app.config import get_settings
from app.database import SessionLocal, init_db
from app.embeddings import VectorIndex, get_embedder
from app.models import EquipmentLog


def record_text(record: EquipmentLog) -> str:
    return f"[{record.equipment_type}] {record.description} (location: {record.location}, status: {record.status})"


def main():
    settings = get_settings()
    init_db()
    db = SessionLocal()
    try:
        records = db.query(EquipmentLog).all()
        if not records:
            print("No records found. Run data/seed_data.py first.")
            return

        embedder = get_embedder()
        texts = [record_text(r) for r in records]
        vectors = embedder.embed(texts)

        index = VectorIndex(dim=vectors.shape[1], index_path=settings.index_path, meta_path=settings.meta_path)
        index.add(vectors, [r.id for r in records])
        index.save()

        for r in records:
            r.embedded = 1
        db.commit()

        print(f"Indexed {len(records)} records -> {settings.index_path}")
    finally:
        db.close()


if __name__ == "__main__":
    main()
