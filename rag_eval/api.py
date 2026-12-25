"""FastAPI application.

Run: uvicorn rag_eval.api:app --reload
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from . import __version__
from .config import Settings, get_settings
from .ingest import ingest_directory
from .pipeline import RagPipeline

log = logging.getLogger(__name__)


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000, examples=["How many vacation days?"])
    top_k: int | None = Field(default=None, ge=1, le=50)


class Citation(BaseModel):
    source: str
    chunk: int
    score: float
    text: str


class AskResponse(BaseModel):
    answer: str
    citations: list[Citation]
    provider: str
    embedding_provider: str
    latency_ms: float
    retrieval_ms: float
    generation_ms: float


class IngestRequest(BaseModel):
    path: str = Field(examples=["./docs"])


class IngestResponse(BaseModel):
    files: int
    chunks: int
    seconds: float
    sources: list[str]
    collection_size: int


class HealthResponse(BaseModel):
    status: str
    version: str
    chunks_indexed: int
    sources: list[str]
    generation_provider: str
    embedding_provider: str


def create_app(settings: Settings | None = None, pipeline: RagPipeline | None = None) -> FastAPI:
    settings = settings or get_settings()
    # uvicorn configures only its own loggers; make the app's INFO lines visible too.
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.settings = settings
        app.state.pipeline = pipeline or RagPipeline(settings)
        warm = app.state.pipeline.warmup()
        log.info(
            "ready: generator=%s embedder=%s chunks=%d (model warm-up %.1fs)",
            app.state.pipeline.generator.name,
            app.state.pipeline.embedder.name,
            app.state.pipeline.store.count,
            warm,
        )
        yield

    app = FastAPI(
        title="rag-eval-service",
        version=__version__,
        description="Retrieval-Augmented Generation over local documents, with citations.",
        lifespan=lifespan,
    )

    def get_pipeline(request: Request) -> RagPipeline:
        return request.app.state.pipeline

    @app.get("/health", response_model=HealthResponse)
    def health(p: RagPipeline = Depends(get_pipeline)) -> HealthResponse:
        return HealthResponse(
            status="ok",
            version=__version__,
            chunks_indexed=p.store.count,
            sources=p.store.sources(),
            generation_provider=p.generator.name,
            embedding_provider=p.embedder.name,
        )

    @app.post("/ask", response_model=AskResponse)
    def ask(req: AskRequest, p: RagPipeline = Depends(get_pipeline)) -> AskResponse:
        if p.store.count == 0:
            raise HTTPException(status_code=409, detail="No documents ingested yet")
        k = min(req.top_k or p.settings.default_top_k, p.settings.max_top_k)
        result = p.ask(req.question, top_k=k)
        return AskResponse(**result.to_dict())

    @app.post("/ingest", response_model=IngestResponse)
    def ingest(req: IngestRequest, p: RagPipeline = Depends(get_pipeline)) -> IngestResponse:
        base = p.settings.allowed_ingest_base.resolve()
        target = Path(req.path).resolve()
        if not target.is_relative_to(base):
            raise HTTPException(status_code=403, detail=f"Path must be inside allowed base {base}")
        if not target.exists():
            raise HTTPException(status_code=404, detail=f"{target} does not exist")
        report = ingest_directory(
            target, p.store, p.embedder, p.settings.chunk_size, p.settings.chunk_overlap
        )
        return IngestResponse(**report.to_dict(), collection_size=p.store.count)

    return app


app = create_app()
