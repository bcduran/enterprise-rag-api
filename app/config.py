from functools import lru_cache
from typing import Optional
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "Enterprise Equipment RAG API"
    database_url: str = "sqlite:///./data/equipment.db"
    index_path: str = "./data/faiss.index"
    meta_path: str = "./data/faiss_meta.json"

    embedding_provider: str = "tfidf"  # tfidf | openai | huggingface
    llm_provider: str = "none"  # none | openai | azure_openai

    openai_api_key: Optional[str] = None
    openai_embedding_model: str = "text-embedding-3-small"
    openai_chat_model: str = "gpt-4o-mini"

    azure_openai_api_key: Optional[str] = None
    azure_openai_endpoint: Optional[str] = None
    azure_openai_deployment: Optional[str] = None
    azure_openai_api_version: str = "2024-05-01-preview"

    huggingface_embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    top_k_default: int = 5

    model_config = SettingsConfigDict(env_file=".env")


@lru_cache
def get_settings() -> Settings:
    return Settings()
