"""Pluggable embedding providers.

Each provider exposes `embed(texts) -> list[list[float]]`, `name` and `dimension`.
Add a provider by subclassing `EmbeddingProvider` and registering it in `get_embedder`.
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod

import httpx

from .config import Settings, get_settings


class EmbeddingProvider(ABC):
    name: str

    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]: ...

    def embed_one(self, text: str) -> list[float]:
        return self.embed([text])[0]


class LocalEmbedder(EmbeddingProvider):
    """sentence-transformers model running on CPU. Loaded lazily on first use."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.name = f"local:{model_name}"
        self._model_name = model_name
        self._model = None

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self._model_name, device="cpu")
        return self._model

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self._load().encode(
            texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False
        )
        return [v.tolist() for v in vectors]


class HashEmbedder(EmbeddingProvider):
    """Deterministic, dependency-free embedder (hashed unigrams + bigrams, L2-normalised).

    Not semantically meaningful; it exists so tests and smoke checks run offline and fast.
    """

    _STOPWORDS = frozenset(
        "a an and are as at be by for from has have in is it of on or that the to was what "
        "when which who will with your you".split()
    )

    def __init__(self, dimension: int = 2048) -> None:
        self.name = f"hash:{dimension}"
        self.dimension = dimension

    @classmethod
    def _tokens(cls, text: str) -> list[str]:
        import re

        return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in cls._STOPWORDS]

    def embed(self, texts: list[str]) -> list[list[float]]:
        import hashlib
        import math
        from collections import Counter

        out: list[list[float]] = []
        for text in texts:
            vec = [0.0] * self.dimension
            toks = self._tokens(text)
            bigrams = [f"{a} {b}" for a, b in zip(toks, toks[1:], strict=False)]
            for gram, count in Counter(toks + bigrams).items():
                h = int.from_bytes(hashlib.blake2b(gram.encode(), digest_size=8).digest(), "big")
                vec[h % self.dimension] += math.sqrt(count)  # sublinear term frequency
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            out.append([v / norm for v in vec])
        return out


class OpenAIEmbedder(EmbeddingProvider):
    """OpenAI embeddings via plain HTTP (no SDK dependency)."""

    def __init__(self, api_key: str, model: str = "text-embedding-3-small") -> None:
        self.name = f"openai:{model}"
        self._key = api_key
        self._model = model
        self._base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        resp = httpx.post(
            f"{self._base}/embeddings",
            headers={"Authorization": f"Bearer {self._key}"},
            json={"model": self._model, "input": texts},
            timeout=60,
        )
        resp.raise_for_status()
        data = sorted(resp.json()["data"], key=lambda d: d["index"])
        return [d["embedding"] for d in data]


def get_embedder(settings: Settings | None = None) -> EmbeddingProvider:
    s = settings or get_settings()
    if s.embedding_provider == "openai":
        if not s.openai_api_key:
            raise RuntimeError("RAG_EMBEDDING_PROVIDER=openai requires OPENAI_API_KEY")
        return OpenAIEmbedder(s.openai_api_key, s.openai_embedding_model)
    if s.embedding_provider == "local":
        return LocalEmbedder(s.local_embedding_model)
    if s.embedding_provider == "hash":
        return HashEmbedder()
    raise ValueError(f"Unknown embedding provider: {s.embedding_provider!r}")
