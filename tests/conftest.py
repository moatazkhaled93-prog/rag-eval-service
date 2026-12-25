"""Shared fixtures.

The real sentence-transformers model is used for ingestion/API tests (it is small and runs on
CPU in well under a second per batch once loaded). It is loaded once per session.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from rag_eval.config import Settings
from rag_eval.embeddings import LocalEmbedder
from rag_eval.generation import ExtractiveGenerator
from rag_eval.ingest import ingest_directory
from rag_eval.pipeline import RagPipeline
from rag_eval.store import VectorStore

DOCS_DIR = Path(__file__).resolve().parent.parent / "docs"


@pytest.fixture(scope="session")
def embedder() -> LocalEmbedder:
    return LocalEmbedder("all-MiniLM-L6-v2")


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
def ingested_store(store: VectorStore, embedder: LocalEmbedder, settings: Settings) -> VectorStore:
    ingest_directory(DOCS_DIR, store, embedder, settings.chunk_size, settings.chunk_overlap)
    return store


@pytest.fixture
def pipeline(
    settings: Settings, ingested_store: VectorStore, embedder: LocalEmbedder
) -> RagPipeline:
    return RagPipeline(
        settings=settings,
        store=ingested_store,
        embedder=embedder,
        generator=ExtractiveGenerator(),
    )
