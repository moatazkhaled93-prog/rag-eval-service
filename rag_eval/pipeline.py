"""The RAG pipeline: embed question -> retrieve -> generate, with timing."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass

from .config import Settings, get_settings
from .embeddings import EmbeddingProvider, get_embedder
from .generation import Generator, select_generator
from .store import Hit, VectorStore


@dataclass
class Answer:
    answer: str
    citations: list[Hit]
    provider: str
    embedding_provider: str
    latency_ms: float
    retrieval_ms: float
    generation_ms: float

    def to_dict(self) -> dict:
        d = asdict(self)
        d["citations"] = [asdict(c) for c in self.citations]
        return d


class RagPipeline:
    def __init__(
        self,
        settings: Settings | None = None,
        store: VectorStore | None = None,
        embedder: EmbeddingProvider | None = None,
        generator: Generator | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.store = store or VectorStore(self.settings.chroma_dir, self.settings.collection)
        self.embedder = embedder or get_embedder(self.settings)
        self.generator = generator or select_generator(self.settings)

    def warmup(self) -> float:
        """Load the embedding model now rather than on the first request. Returns seconds taken."""
        t0 = time.perf_counter()
        self.embedder.embed_one("warmup")
        return time.perf_counter() - t0

    def retrieve(self, question: str, top_k: int) -> list[Hit]:
        return self.store.query(self.embedder.embed_one(question), top_k)

    def ask(self, question: str, top_k: int | None = None) -> Answer:
        k = top_k or self.settings.default_top_k
        t0 = time.perf_counter()
        hits = self.retrieve(question, k)
        t1 = time.perf_counter()
        text = self.generator.generate(question, hits)
        t2 = time.perf_counter()
        return Answer(
            answer=text,
            citations=hits,
            provider=self.generator.name,
            embedding_provider=self.embedder.name,
            latency_ms=round((t2 - t0) * 1000, 2),
            retrieval_ms=round((t1 - t0) * 1000, 2),
            generation_ms=round((t2 - t1) * 1000, 2),
        )
