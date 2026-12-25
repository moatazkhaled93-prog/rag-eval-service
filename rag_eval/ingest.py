"""Ingest .md / .txt files from a directory into the vector store.

Usage: python -m rag_eval.ingest ./docs [--chunk-size N] [--chunk-overlap N]
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from .chunking import chunk_text
from .config import Settings, get_settings
from .embeddings import EmbeddingProvider, get_embedder
from .store import VectorStore

log = logging.getLogger(__name__)
SUPPORTED = {".md", ".txt"}


@dataclass
class IngestReport:
    files: int
    chunks: int
    seconds: float
    sources: list[str]

    def to_dict(self) -> dict:
        return {
            "files": self.files,
            "chunks": self.chunks,
            "seconds": round(self.seconds, 2),
            "sources": self.sources,
        }


def discover_files(root: Path) -> list[Path]:
    if root.is_file():
        return [root] if root.suffix.lower() in SUPPORTED else []
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED)


def ingest_directory(
    root: Path,
    store: VectorStore,
    embedder: EmbeddingProvider,
    chunk_size: int,
    chunk_overlap: int,
) -> IngestReport:
    """Chunk, embed and upsert every supported file under `root`.

    The `source` metadata is the path relative to `root`, so results are stable regardless
    of where the repo is checked out. Re-ingesting a file replaces its previous chunks.
    """
    t0 = time.perf_counter()
    files = discover_files(root)
    base = root if root.is_dir() else root.parent
    total_chunks = 0
    sources: list[str] = []
    for path in files:
        source = path.relative_to(base).as_posix()
        text = path.read_text(encoding="utf-8", errors="replace")
        chunks = chunk_text(text, chunk_size, chunk_overlap)
        if not chunks:
            continue
        store.delete_source(source)
        embeddings = embedder.embed([c.text for c in chunks])
        store.add(
            ids=[f"{source}::{c.index}" for c in chunks],
            texts=[c.text for c in chunks],
            embeddings=embeddings,
            metadatas=[
                {"source": source, "chunk": c.index, "start": c.start, "end": c.end} for c in chunks
            ],
        )
        total_chunks += len(chunks)
        sources.append(source)
        log.info("ingested %s -> %d chunks", source, len(chunks))
    return IngestReport(
        files=len(sources), chunks=total_chunks, seconds=time.perf_counter() - t0, sources=sources
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ingest documents into the vector store.")
    parser.add_argument("path", type=Path, help="Directory (or single file) to ingest")
    parser.add_argument("--chunk-size", type=int, default=None)
    parser.add_argument("--chunk-overlap", type=int, default=None)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    s: Settings = get_settings()
    size = args.chunk_size or s.chunk_size
    overlap = args.chunk_overlap if args.chunk_overlap is not None else s.chunk_overlap
    if not args.path.exists():
        print(f"error: {args.path} does not exist", file=sys.stderr)
        return 2
    store = VectorStore(s.chroma_dir, s.collection)
    embedder = get_embedder(s)
    report = ingest_directory(args.path, store, embedder, size, overlap)
    print(
        f"Ingested {report.files} files -> {report.chunks} chunks in {report.seconds:.1f}s "
        f"(embedder={embedder.name}, chunk_size={size}, overlap={overlap}, "
        f"collection now has {store.count} chunks)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
