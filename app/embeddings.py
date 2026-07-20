"""
Embedding + vector index layer.

Provider-agnostic embeddings (local TF-IDF/hashing fallback, OpenAI, or
Hugging Face sentence-transformers) backed by a FAISS vector index,
enabling semantic search over structured and unstructured maintenance
data. A lightweight, self-hosted stand-in for a managed vector DB
(Pinecone/Weaviate).
"""
import json
import os
from typing import List, Tuple

import numpy as np
import faiss

from app.config import get_settings


class TfidfEmbedder:
    """Local, network-free fallback embedder - keeps the pipeline CI-safe."""

    def __init__(self, dim: int = 256):
        from sklearn.feature_extraction.text import HashingVectorizer

        self.dim = dim
        self.vectorizer = HashingVectorizer(n_features=dim, alternate_sign=False, norm="l2")

    def embed(self, texts: List[str]) -> np.ndarray:
        return self.vectorizer.transform(texts).toarray().astype("float32")


class OpenAIEmbedder:
    def __init__(self):
        from app.llm_client import get_llm_client

        client = get_llm_client()
        if client is None:
            raise RuntimeError("OpenAI/Azure OpenAI credentials not configured")
        self.client = client

    def embed(self, texts: List[str]) -> np.ndarray:
        vectors = self.client.embed(texts)
        return np.array(vectors, dtype="float32")


class HuggingFaceEmbedder:
    """Optional heavier backend - lazy import so it's not a hard dependency."""

    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)

    def embed(self, texts: List[str]) -> np.ndarray:
        return np.array(self.model.encode(texts), dtype="float32")


def get_embedder():
    settings = get_settings()
    if settings.embedding_provider == "openai":
        return OpenAIEmbedder()
    if settings.embedding_provider == "huggingface":
        return HuggingFaceEmbedder(settings.huggingface_embedding_model)
    return TfidfEmbedder()


class VectorIndex:
    """Thin FAISS wrapper that persists row metadata alongside the index."""

    def __init__(self, dim: int, index_path: str, meta_path: str):
        self.dim = dim
        self.index_path = index_path
        self.meta_path = meta_path
        self.index = faiss.IndexFlatIP(dim)
        self.meta: List[int] = []  # FAISS row -> DB record id

    @staticmethod
    def _normalize(vectors: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1e-8
        return vectors / norms

    def add(self, vectors: np.ndarray, record_ids: List[int]):
        vectors = self._normalize(vectors)
        self.index.add(vectors)
        self.meta.extend(record_ids)

    def search(self, query_vector: np.ndarray, top_k: int) -> List[Tuple[int, float]]:
        if self.index.ntotal == 0:
            return []
        query_vector = self._normalize(query_vector)
        scores, idxs = self.index.search(query_vector, min(top_k, self.index.ntotal))
        results = []
        for score, idx in zip(scores[0], idxs[0]):
            if idx == -1:
                continue
            results.append((self.meta[idx], float(score)))
        return results

    def save(self):
        os.makedirs(os.path.dirname(self.index_path) or ".", exist_ok=True)
        faiss.write_index(self.index, self.index_path)
        with open(self.meta_path, "w") as f:
            json.dump(self.meta, f)

    @classmethod
    def load(cls, dim: int, index_path: str, meta_path: str) -> "VectorIndex":
        obj = cls(dim, index_path, meta_path)
        if os.path.exists(index_path) and os.path.exists(meta_path):
            obj.index = faiss.read_index(index_path)
            with open(meta_path) as f:
                obj.meta = json.load(f)
        return obj
