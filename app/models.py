import datetime

from sqlalchemy import Column, Integer, String, Text, DateTime, JSON
from sqlalchemy.orm import declarative_base

Base = declarative_base()


class EquipmentLog(Base):
    __tablename__ = "equipment_logs"

    id = Column(Integer, primary_key=True, index=True)
    equipment_id = Column(String(50), index=True, nullable=False)
    equipment_type = Column(String(100), nullable=False)
    location = Column(String(100), nullable=False)
    description = Column(Text, nullable=False)
    status = Column(String(50), default="operational")
    last_maintenance_date = Column(String(20), nullable=True)

    # AI-enriched fields (populated by the tagging/classification layer)
    ai_tags = Column(JSON, nullable=True)
    ai_category = Column(String(100), nullable=True)
    ai_severity = Column(String(20), nullable=True)
    embedded = Column(Integer, default=0)  # 1 once the record is in the vector index

    created_at = Column(DateTime, default=datetime.datetime.utcnow)
