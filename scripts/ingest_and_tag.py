"""
Batch job: runs the AI tagging/classification/enrichment layer over every
record that hasn't been tagged yet, turning raw text into structured,
AI-accessible metadata.
"""
from app.database import SessionLocal, init_db
from app.models import EquipmentLog
from app.tagging import ai_tag_record


def main():
    init_db()
    db = SessionLocal()
    try:
        records = db.query(EquipmentLog).filter(EquipmentLog.ai_category.is_(None)).all()
        for r in records:
            result = ai_tag_record(r.equipment_type, r.description)
            r.ai_tags = result.get("tags")
            r.ai_category = result.get("category")
            r.ai_severity = result.get("severity")
        db.commit()
        print(f"Tagged {len(records)} records.")
    finally:
        db.close()


if __name__ == "__main__":
    main()
