"""Thin wrapper around a persistent on-disk ChromaDB collection."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import chromadb
from chromadb.config import Settings as ChromaSettings


@dataclass(frozen=True)
class Hit:
    source: str
    chunk: int
    text: str
    score: float  # cosine similarity in [0, 1]; higher is better


class VectorStore:
    def __init__(self, chroma_dir: Path, collection: str = "documents") -> None:
        chroma_dir.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(
            path=str(chroma_dir),
            settings=ChromaSettings(anonymized_telemetry=False, allow_reset=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=collection, metadata={"hnsw:space": "cosine"}
        )

    @property
    def count(self) -> int:
        return self._collection.count()

    def delete_source(self, source: str) -> None:
        """Remove all chunks previously ingested for `source` (makes re-ingest idempotent)."""
        self._collection.delete(where={"source": source})

    def add(
        self,
        ids: list[str],
        texts: list[str],
        embeddings: list[list[float]],
        metadatas: list[dict],
    ) -> None:
        if not ids:
            return
        self._collection.upsert(
            ids=ids, documents=texts, embeddings=embeddings, metadatas=metadatas
        )

    def query(self, embedding: list[float], top_k: int) -> list[Hit]:
        if self.count == 0:
            return []
        res = self._collection.query(
            query_embeddings=[embedding],
            n_results=min(top_k, self.count),
            include=["documents", "metadatas", "distances"],
        )
        hits: list[Hit] = []
        for doc, meta, dist in zip(
            res["documents"][0], res["metadatas"][0], res["distances"][0], strict=True
        ):
            hits.append(
                Hit(
                    source=str(meta["source"]),
                    chunk=int(meta["chunk"]),
                    text=doc,
                    score=round(1.0 - float(dist), 4),
                )
            )
        return hits

    def sources(self) -> list[str]:
        if self.count == 0:
            return []
        res = self._collection.get(include=["metadatas"])
        return sorted({str(m["source"]) for m in res["metadatas"]})
