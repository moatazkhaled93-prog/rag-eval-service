"""Shared fixtures.

Tests use the offline `HashEmbedder` by default so the suite is hermetic and fast (no model
download, no network). Set RAG_TEST_REAL_EMBEDDER=1 to run the same tests against the real
sentence-transformers model instead.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from rag_eval.config import Settings
from rag_eval.embeddings import EmbeddingProvider, HashEmbedder, LocalEmbedder
from rag_eval.generation import ExtractiveGenerator
from rag_eval.ingest import ingest_directory
from rag_eval.pipeline import RagPipeline
from rag_eval.store import VectorStore

DOCS_DIR = Path(__file__).resolve().parent.parent / "docs"


@pytest.fixture(scope="session")
def embedder() -> EmbeddingProvider:
    if os.environ.get("RAG_TEST_REAL_EMBEDDER") == "1":
        return LocalEmbedder("all-MiniLM-L6-v2")
    return HashEmbedder()


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        chroma_dir=tmp_path / "chroma",
        allowed_ingest_base=DOCS_DIR,
        generation_provider="extractive",
        chunk_size=600,
        chunk_overlap=100,
        _env_file=None,
    )


@pytest.fixture
def store(settings: Settings) -> VectorStore:
    return VectorStore(settings.chroma_dir, settings.collection)


@pytest.fixture
def ingested_store(
    store: VectorStore, embedder: EmbeddingProvider, settings: Settings
) -> VectorStore:
    ingest_directory(DOCS_DIR, store, embedder, settings.chunk_size, settings.chunk_overlap)
    return store


@pytest.fixture
def pipeline(
    settings: Settings, ingested_store: VectorStore, embedder: EmbeddingProvider
) -> RagPipeline:
    return RagPipeline(
        settings=settings,
        store=ingested_store,
        embedder=embedder,
        generator=ExtractiveGenerator(),
    )
