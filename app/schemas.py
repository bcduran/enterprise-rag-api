from typing import List, Optional

from pydantic import BaseModel, ConfigDict


class EquipmentIn(BaseModel):
    equipment_id: str
    equipment_type: str
    location: str
    description: str
    status: str = "operational"
    last_maintenance_date: Optional[str] = None


class EquipmentOut(EquipmentIn):
    model_config = ConfigDict(from_attributes=True)

    id: int
    ai_tags: Optional[List[str]] = None
    ai_category: Optional[str] = None
    ai_severity: Optional[str] = None


class SearchRequest(BaseModel):
    query: str
    top_k: int = 5


class SearchResult(BaseModel):
    record: EquipmentOut
    score: float


class AskRequest(BaseModel):
    question: str
    top_k: int = 5


class AskResponse(BaseModel):
    answer: str
    sources: List[EquipmentOut]
