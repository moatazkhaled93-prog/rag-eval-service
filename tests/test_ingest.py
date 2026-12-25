from pathlib import Path

from rag_eval.ingest import discover_files, ingest_directory

from .conftest import DOCS_DIR


def test_discover_only_supported_files(tmp_path: Path):
    (tmp_path / "a.md").write_text("# A\nhello")
    (tmp_path / "b.txt").write_text("plain text")
    (tmp_path / "c.pdf").write_bytes(b"%PDF")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "d.MD").write_text("nested")
    found = [p.name for p in discover_files(tmp_path)]
    assert found == ["a.md", "b.txt", "d.MD"]


def test_ingest_sample_docs_into_temp_chroma(store, embedder, settings):
    report = ingest_directory(
        DOCS_DIR, store, embedder, settings.chunk_size, settings.chunk_overlap
    )
    assert report.files == 7
    assert report.chunks == store.count > report.files
    assert "travel-policy.md" in report.sources
    assert store.sources() == sorted(report.sources)


def test_reingest_is_idempotent(store, embedder, settings, tmp_path: Path):
    doc = tmp_path / "doc.md"
    doc.write_text("Cats are small carnivorous mammals. " * 40)
    first = ingest_directory(tmp_path, store, embedder, 200, 20)
    count_after_first = store.count
    doc.write_text("Dogs are domesticated descendants of wolves. " * 10)
    second = ingest_directory(tmp_path, store, embedder, 200, 20)
    assert first.chunks > second.chunks
    assert store.count == second.chunks < count_after_first
    hits = store.query(embedder.embed_one("wolves"), top_k=1)
    assert "Dogs" in hits[0].text


def test_metadata_and_scores(ingested_store, embedder):
    hits = ingested_store.query(embedder.embed_one("hotel nightly cap"), top_k=3)
    assert len(hits) == 3
    assert hits[0].source == "travel-policy.md"
    assert all(0.0 <= h.score <= 1.0 for h in hits)
    assert hits[0].score >= hits[1].score >= hits[2].score
    assert isinstance(hits[0].chunk, int)
