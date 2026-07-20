"""
AI-driven data understanding layer.

Takes raw, unstructured maintenance descriptions and enriches SQL records
with structured tags, a category, and a severity level - turning a
conventional relational table into an AI-accessible knowledge layer that
supports semantic search and natural-language queries.

Falls back to a deterministic rule-based tagger when no LLM provider is
configured, so the pipeline is fully runnable offline / in CI.
"""
import json

from app.config import get_settings
from app.llm_client import get_llm_client

CATEGORIES = ["Electrical", "Mechanical", "Software/Control", "Safety", "Other"]
SEVERITIES = ["low", "medium", "high", "critical"]

TAG_KEYWORDS = {
    "overheating": ["Electrical", "high"],
    "vibration": ["Mechanical", "medium"],
    "leak": ["Mechanical", "high"],
    "firmware": ["Software/Control", "medium"],
    "sensor": ["Software/Control", "medium"],
    "short circuit": ["Electrical", "critical"],
    "breaker": ["Electrical", "high"],
    "noise": ["Mechanical", "low"],
    "calibration": ["Software/Control", "low"],
    "corrosion": ["Mechanical", "low"],
    "emergency stop": ["Safety", "critical"],
    "wiring": ["Electrical", "medium"],
}

PROMPT_TEMPLATE = """You are an industrial maintenance data classifier.
Given the equipment log below, return strict JSON with keys:
"tags" (3-6 short keyword tags), "category" (one of {categories}),
"severity" (one of {severities}).

Equipment type: {equipment_type}
Description: {description}

JSON:"""


def rule_based_tag(equipment_type: str, description: str) -> dict:
    text = description.lower()
    matched = [kw for kw in TAG_KEYWORDS if kw in text]
    category, severity = "Other", "low"
    if matched:
        category, severity = TAG_KEYWORDS[matched[0]]
    tags = matched if matched else [equipment_type.lower()]
    return {"tags": tags, "category": category, "severity": severity}


def ai_tag_record(equipment_type: str, description: str) -> dict:
    get_settings()
    client = get_llm_client()

    if client is None:
        return rule_based_tag(equipment_type, description)

    prompt = PROMPT_TEMPLATE.format(
        categories=", ".join(CATEGORIES),
        severities=", ".join(SEVERITIES),
        equipment_type=equipment_type,
        description=description,
    )
    try:
        raw = client.complete(prompt, max_tokens=200, temperature=0)
        data = json.loads(raw)
        data["tags"] = list(data.get("tags", []))[:6]
        if data.get("category") not in CATEGORIES:
            data["category"] = "Other"
        if data.get("severity") not in SEVERITIES:
            data["severity"] = "low"
        return data
    except Exception:
        return rule_based_tag(equipment_type, description)
