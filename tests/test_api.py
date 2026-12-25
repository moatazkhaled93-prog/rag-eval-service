from fastapi.testclient import TestClient

from rag_eval.api import create_app
from rag_eval.pipeline import RagPipeline


def _client(pipeline: RagPipeline) -> TestClient:
    return TestClient(create_app(settings=pipeline.settings, pipeline=pipeline))


def test_health(pipeline):
    with _client(pipeline) as client:
        r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["chunks_indexed"] > 0
    assert body["generation_provider"] == "extractive"
    assert body["embedding_provider"] == pipeline.embedder.name
    assert "support-sla.md" in body["sources"]


def test_ask_returns_citations_and_provider(pipeline):
    with _client(pipeline) as client:
        r = client.post(
            "/ask", json={"question": "What is the per diem for international travel?", "top_k": 3}
        )
    assert r.status_code == 200
    body = r.json()
    assert body["provider"] == "extractive"
    assert len(body["citations"]) == 3
    assert body["citations"][0]["source"] == "travel-policy.md"
    assert {"source", "chunk", "score", "text"} <= body["citations"][0].keys()
    assert "75 USD" in body["answer"]
    assert "[1]" in body["answer"]  # citation marker
    assert body["latency_ms"] > 0


def test_ask_validation(pipeline):
    with _client(pipeline) as client:
        assert client.post("/ask", json={"question": "hi"}).status_code == 422
        assert (
            client.post("/ask", json={"question": "valid question", "top_k": 0}).status_code == 422
        )


def test_ask_on_empty_store_returns_409(settings, store, embedder):
    from rag_eval.generation import ExtractiveGenerator

    empty = RagPipeline(
        settings=settings, store=store, embedder=embedder, generator=ExtractiveGenerator()
    )
    with _client(empty) as client:
        r = client.post("/ask", json={"question": "anything at all?"})
    assert r.status_code == 409


def test_ingest_endpoint_guards_base_dir(settings, store, embedder):
    from rag_eval.generation import ExtractiveGenerator

    p = RagPipeline(
        settings=settings, store=store, embedder=embedder, generator=ExtractiveGenerator()
    )
    with _client(p) as client:
        forbidden = client.post("/ingest", json={"path": "/etc"})
        assert forbidden.status_code == 403
        missing = client.post("/ingest", json={"path": str(settings.allowed_ingest_base / "nope")})
        assert missing.status_code == 404
        ok = client.post("/ingest", json={"path": str(settings.allowed_ingest_base)})
        assert ok.status_code == 200
        assert ok.json()["files"] == 7
        assert ok.json()["collection_size"] == ok.json()["chunks"]
