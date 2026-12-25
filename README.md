# rag-eval-service

A small Retrieval-Augmented Generation (RAG) service over a folder of Markdown/text documents,
with a reproducible evaluation harness that reports retrieval quality and latency.

It runs fully offline by default (local CPU embeddings, extractive answers) and can switch to
Ollama or OpenAI for generation through environment variables, without code changes.

- **Stack:** Python 3.10+, FastAPI, ChromaDB (persistent, on disk), sentence-transformers
- **Author:** Moataz Khaled, backend engineer / team lead, Alexandria, Egypt
  ([GitHub](https://github.com/moatazkhaled93-prog), [LinkedIn](https://linkedin.com/in/moataz-khaled))
- **License:** MIT

## Architecture

```
            ingest (CLI or POST /ingest)                        ask (POST /ask)
   ┌────────────────────────────────────────┐        ┌──────────────────────────────────┐
   │ docs/*.md, *.txt                       │        │ question, top_k                  │
   │   └─ chunking.py  (600 chars, 100 ovl) │        │   └─ embeddings.py  (same model) │
   │        └─ embeddings.py                │        │        └─ store.py  (cosine kNN) │
   │             └─ store.py  ──────────────┼──┐  ┌──┼──────────── hits + scores        │
   └────────────────────────────────────────┘  │  │  │   └─ generation.py               │
                                               ▼  ▼  │        extractive | ollama | openai
                                   ┌──────────────────┐   └─ answer + [n] citations     │
                                   │ ChromaDB on disk │                                  │
                                   │ data/chroma/     │  evaluate.py replays evals/qa.jsonl
                                   └──────────────────┘  through the same pipeline
```

| Module | Responsibility |
|---|---|
| `rag_eval/chunking.py` | Deterministic character-window chunker, snaps to paragraph/sentence boundaries, overlap |
| `rag_eval/embeddings.py` | `LocalEmbedder` (sentence-transformers, CPU) and `OpenAIEmbedder` (plain HTTP) |
| `rag_eval/store.py` | Persistent Chroma collection (cosine), upsert per source, query returns `Hit(source, chunk, text, score)` |
| `rag_eval/generation.py` | `ExtractiveGenerator`, `OllamaGenerator`, `OpenAIGenerator`, and the `auto` selection policy |
| `rag_eval/pipeline.py` | `RagPipeline.ask()` = embed, retrieve, generate, with per-stage timing |
| `rag_eval/api.py` | FastAPI app: `/health`, `/ask`, `/ingest` (path restricted to an allowed base dir) |
| `rag_eval/ingest.py` | `python -m rag_eval.ingest <dir>` |
| `rag_eval/evaluate.py` | `python -m rag_eval.evaluate <jsonl>`: hit@1, hit@3, MRR, latency percentiles, answer match |

## Quickstart

```bash
git clone https://github.com/moatazkhaled93-prog/rag-eval-service
cd rag-eval-service
make install          # creates ./.venv, installs CPU-only torch and the project
make ingest           # chunks + embeds ./docs into ./data/chroma (downloads the ~90 MB model once)
make run              # API on http://localhost:8000  (docs at /docs)
```

In another terminal:

```bash
curl -s localhost:8000/health | jq
curl -s -X POST localhost:8000/ask \
  -H 'content-type: application/json' \
  -d '{"question": "What is the per diem for international travel?", "top_k": 3}' | jq
```

Run the evaluation and the tests:

```bash
make eval             # writes evals/results/latest.json and a timestamped copy, prints a table
make test             # pytest
make lint             # ruff check + format check
```

Configuration is read from environment variables (prefix `RAG_`) or a `.env` file; see
[`.env.example`](.env.example) for every option.

## API

### `POST /ask`

Request:

```json
{"question": "What is the per diem for international travel?", "top_k": 3}
```

Response (abridged; `text` of each citation omitted):

```json
{
  "answer": "The daily meal allowance (per diem) is 55 USD for domestic travel and 75 USD for international travel. [1] Per diem covers meals and incidentals; receipts are not required for per diem claims. [1] Stays with friends or family are reimbursed at a flat 40 USD per night in lieu of a hotel. [1]",
  "citations": [
    {"source": "travel-policy.md", "chunk": 1, "score": 0.6888},
    {"source": "travel-policy.md", "chunk": 2, "score": 0.4467},
    {"source": "travel-policy.md", "chunk": 0, "score": 0.2819}
  ],
  "provider": "extractive",
  "embedding_provider": "local:all-MiniLM-L6-v2",
  "latency_ms": 38.3,
  "retrieval_ms": 37.53,
  "generation_ms": 0.77
}
```

`[n]` markers in the answer refer to the n-th citation. `score` is cosine similarity (0 to 1).
Returns `409` if nothing has been ingested yet, `422` on invalid input.

### `GET /health`

```json
{
  "status": "ok",
  "version": "0.1.0",
  "chunks_indexed": 29,
  "sources": ["api-rate-limits.md", "data-retention.md", "deployment-process.md", "..."],
  "generation_provider": "extractive",
  "embedding_provider": "local:all-MiniLM-L6-v2"
}
```

### `POST /ingest`

```bash
curl -s -X POST localhost:8000/ingest -H 'content-type: application/json' -d '{"path": "./docs"}'
# {"files": 7, "chunks": 29, "seconds": 1.95, "sources": [...], "collection_size": 29}
```

The path must resolve inside `RAG_ALLOWED_INGEST_BASE` (default `./docs`); anything else is
rejected with `403`. Re-ingesting a file replaces its previous chunks.

## Providers

| Role | Provider | Enabled when | Notes |
|---|---|---|---|
| Embeddings | `local` (default) | always | `all-MiniLM-L6-v2`, 384-dim, CPU, normalised vectors |
| Embeddings | `openai` | `RAG_EMBEDDING_PROVIDER=openai` and `OPENAI_API_KEY` | `text-embedding-3-small`; re-ingest after switching (vectors are not comparable across models) |
| Generation | `extractive` (default fallback) | always | offline; ranks sentences from retrieved chunks by lexical overlap with the question |
| Generation | `ollama` | host at `OLLAMA_HOST` answers `/api/tags` **and** has `RAG_OLLAMA_MODEL` pulled | checked once at startup with a 1.5 s timeout |
| Generation | `openai` | `OPENAI_API_KEY` set | `gpt-4o-mini` by default, temperature 0 |

`RAG_GENERATION_PROVIDER=auto` (default) tries `openai`, then `ollama`, then `extractive`.
An explicitly requested provider that is not usable falls back to `extractive` with a warning
instead of failing startup. The provider actually used is returned in every `/ask` response and
in `/health`.

## Evaluation results

Dataset: [`evals/qa.jsonl`](evals/qa.jsonl), 26 question / expected-answer / expected-source
triples over the 7 sample documents in [`docs/`](docs/). Reference output:
[`evals/results/reference.json`](evals/results/reference.json).

Run on 2026-12-26 (recorded as `2026-12-25T22:44:43Z`), Linux x86_64, **CPU only**, model
warm-up excluded from latency:

| Metric | Value |
|---|---|
| Questions | 26 |
| top_k | 3 |
| Retrieval hit@1 | 0.962 |
| Retrieval hit@3 | 1.000 |
| Retrieval MRR | 0.974 |
| Answer contains expected (indicative) | 0.846 |
| Latency p50 (end-to-end) | 11.9 ms |
| Latency p95 (end-to-end) | 18.7 ms |
| Retrieval p50 | 11.6 ms |
| Generator | `extractive` |
| Embedder | `local:all-MiniLM-L6-v2` |
| Chunking | size=600, overlap=100 |

What the numbers mean, honestly:

- **Retrieval** is the metric this project is really about. 25 of 26 questions retrieve the
  correct document at rank 1; the one miss ("What time is the daily standup?") ranks the support
  SLA document (which talks about hours and times) above the onboarding guide, and the correct
  document still appears at rank 3.
- **Answer match** is only *indicative* for the `extractive` generator: it echoes document
  sentences ranked by word overlap, so it fails when the best-matching sentence is a table row
  or when the fact lives in a sentence that shares few words with the question (4 of 26 here).
  The metric is meant for comparing real generators (`ollama`, `openai`), which were not
  available on the machine used for this run, so no LLM answer-quality figure is claimed.
- **Latency** is measured in-process (no HTTP). Over HTTP on the same machine `/ask` takes
  roughly 30 to 40 ms. The first request after a cold start used to pay the ~7 s model load;
  the service now warms the model during startup.

Re-run with `make eval`; a timestamped JSON plus `latest.json` are written to `evals/results/`
(git-ignored except `reference.json`).

## Design notes

**Why 600-character chunks with 100 overlap.** The sample documents are short policy pages with
headed sections of one to three paragraphs. 600 characters keeps one section (heading plus its
paragraph) inside a single chunk most of the time, which is what makes hit@1 high: the question
usually matches a chunk that contains the whole relevant section rather than half of it. The
chunker snaps to paragraph, line or sentence boundaries within the last third of the window so a
sentence is rarely cut. 100 characters of overlap means a fact that straddles a boundary is still
retrievable from at least one chunk. Both values are configurable (`RAG_CHUNK_SIZE`,
`RAG_CHUNK_OVERLAP`, or `--chunk-size/--chunk-overlap` on the ingest CLI) and the evaluation
harness exists precisely so that changing them is a measured decision.

**Why an extractive fallback.** A RAG service whose tests and evaluation require an API key or a
running LLM cannot be verified in CI or on a laptop without network access. The extractive
generator makes the whole pipeline (ingest, retrieve, cite, serve, evaluate) work offline and
deterministically; it is a baseline, not an attempt to replace an LLM, and it is labelled as such
in every response.

**Why plain HTTP for OpenAI and Ollama.** Both APIs are two small JSON endpoints. Calling them
with `httpx` avoids two SDK dependencies and makes the request shape visible in the code.

**How to add a provider.** Subclass `Generator` (or `EmbeddingProvider`), implement
`generate(question, hits) -> str` (or `embed(texts)`), give it a `name`, and add a branch in
`select_generator` (or `get_embedder`). The `name` flows automatically into `/ask`, `/health`
and the evaluation output.

**Why `source` is a relative path.** Chunk metadata stores the path relative to the ingested
directory, so results and the evaluation dataset are stable regardless of where the repository
is checked out.

## Limitations

- Lexical-overlap extractive answers are a baseline; they cannot synthesise across chunks and
  handle tables poorly.
- The embedding model and chunk sizes are tuned for short English policy documents. Long
  documents, code or non-English text would need a different model and chunking strategy.
- No authentication on the API; it is meant to run behind something that provides it.
- Chroma is used as a single-process embedded store; concurrent writers are not supported.
- The evaluation dataset is small (26 questions) and written by the same person who wrote the
  documents; it demonstrates the harness, not a benchmark.
- Only `.md` and `.txt` files are ingested.

## Roadmap

- Hybrid retrieval (BM25 + vectors) and a reranker, measured against the current baseline.
- Streaming responses for LLM generators.
- Evaluation of answer faithfulness (does the answer only use the cited chunks) once a local
  LLM is part of the reference run.
- Per-chunk `start`/`end` offsets are already stored; expose them for highlighting in a UI.
- Incremental ingest (skip unchanged files by content hash).

## Project layout

```
rag_eval/            package (see table above)
docs/                7 sample documents (invented sample content, clearly fictional)
evals/qa.jsonl       evaluation dataset
evals/results/       reference.json is committed; other runs are git-ignored
tests/               pytest suite (23 tests): chunking, ingestion into a temp Chroma dir,
                     API via TestClient with the extractive provider, evaluation on a tiny set
.github/workflows/   ruff + pytest (hermetic: offline hash embedder, no model download)
```

## Development

```bash
make install && make test && make lint
```

Tests use a deterministic offline `HashEmbedder` (no network, no model download) and a temporary Chroma
directory per test, so the suite is hermetic and CI is fast. Set `RAG_TEST_REAL_EMBEDDER=1` to run
the same tests against the real sentence-transformers model. The full
suite runs in about 20 seconds on a laptop once the model is cached.
