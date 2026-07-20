"""
Thin, provider-agnostic LLM client.

Supports OpenAI and Azure OpenAI out of the box behind a single interface,
so the rest of the app never depends on a specific vendor SDK/response
shape. Returns
None when no provider is configured, letting callers fall back to
deterministic logic instead of crashing, which keeps the pipeline runnable
in CI and offline demos without API keys.
"""
from typing import List, Optional

from app.config import get_settings


class BaseLLMClient:
    def complete(self, prompt: str, max_tokens: int = 300, temperature: float = 0.2) -> str:
        raise NotImplementedError

    def embed(self, texts: List[str]) -> List[List[float]]:
        raise NotImplementedError


class OpenAIClient(BaseLLMClient):
    def __init__(self, api_key: str, chat_model: str, embedding_model: str):
        from openai import OpenAI

        self.client = OpenAI(api_key=api_key)
        self.chat_model = chat_model
        self.embedding_model = embedding_model

    def complete(self, prompt: str, max_tokens: int = 300, temperature: float = 0.2) -> str:
        resp = self.client.chat.completions.create(
            model=self.chat_model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            temperature=temperature,
        )
        return resp.choices[0].message.content

    def embed(self, texts: List[str]) -> List[List[float]]:
        resp = self.client.embeddings.create(model=self.embedding_model, input=texts)
        return [d.embedding for d in resp.data]


class AzureOpenAIClient(BaseLLMClient):
    def __init__(self, api_key: str, endpoint: str, deployment: str, api_version: str):
        from openai import AzureOpenAI

        self.client = AzureOpenAI(api_key=api_key, azure_endpoint=endpoint, api_version=api_version)
        self.deployment = deployment

    def complete(self, prompt: str, max_tokens: int = 300, temperature: float = 0.2) -> str:
        resp = self.client.chat.completions.create(
            model=self.deployment,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            temperature=temperature,
        )
        return resp.choices[0].message.content

    def embed(self, texts: List[str]) -> List[List[float]]:
        resp = self.client.embeddings.create(model=self.deployment, input=texts)
        return [d.embedding for d in resp.data]


def get_llm_client() -> Optional[BaseLLMClient]:
    settings = get_settings()

    if settings.llm_provider == "openai" and settings.openai_api_key:
        return OpenAIClient(
            api_key=settings.openai_api_key,
            chat_model=settings.openai_chat_model,
            embedding_model=settings.openai_embedding_model,
        )

    if settings.llm_provider == "azure_openai" and settings.azure_openai_api_key:
        return AzureOpenAIClient(
            api_key=settings.azure_openai_api_key,
            endpoint=settings.azure_openai_endpoint,
            deployment=settings.azure_openai_deployment,
            api_version=settings.azure_openai_api_version,
        )

    return None
