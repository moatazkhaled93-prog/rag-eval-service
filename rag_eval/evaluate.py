"""Evaluation harness.

Usage: python -m rag_eval.evaluate evals/qa.jsonl [--top-k 3] [--out evals/results]

Each JSONL line: {"question": str, "answer": str, "source": str}
  - `source` is the expected document (relative path as stored in metadata).
  - `answer` is a short substring expected in a good generated answer.

Metrics:
  - hit@1, hit@3: fraction of questions whose expected source appears in the top 1 / 3 hits
  - MRR: mean reciprocal rank of the expected source (0 if absent from top_k)
  - p50 / p95 end-to-end latency (ms) after a warm-up call, plus retrieval-only p50
  - answer_match: fraction of answers containing the expected substring (case-insensitive).
    Reported for every provider; for `extractive` it is only indicative, because that
    provider echoes document sentences rather than composing an answer.
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from . import __version__
from .config import get_settings
from .pipeline import RagPipeline


@dataclass
class EvalRow:
    question: str
    expected_source: str
    expected_answer: str
    retrieved: list[str]
    rank: int | None  # 1-based rank of expected source, None if not retrieved
    answer: str
    answer_match: bool
    latency_ms: float
    retrieval_ms: float


@dataclass
class EvalResult:
    n: int
    top_k: int
    hit_at_1: float
    hit_at_3: float
    mrr: float
    answer_match_rate: float
    latency_p50_ms: float
    latency_p95_ms: float
    retrieval_p50_ms: float
    generation_provider: str
    embedding_provider: str
    chunk_size: int
    chunk_overlap: int
    timestamp: str
    machine: str
    rows: list[EvalRow] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = {k: v for k, v in self.__dict__.items() if k != "rows"}
        d["version"] = __version__
        d["rows"] = [r.__dict__ for r in self.rows]
        return d

    def markdown_table(self) -> str:
        indicative = " (indicative)" if self.generation_provider == "extractive" else ""
        lines = [
            "| Metric | Value |",
            "|---|---|",
            f"| Questions | {self.n} |",
            f"| top_k | {self.top_k} |",
            f"| Retrieval hit@1 | {self.hit_at_1:.3f} |",
            f"| Retrieval hit@3 | {self.hit_at_3:.3f} |",
            f"| Retrieval MRR | {self.mrr:.3f} |",
            f"| Answer contains expected{indicative} | {self.answer_match_rate:.3f} |",
            f"| Latency p50 (end-to-end) | {self.latency_p50_ms:.1f} ms |",
            f"| Latency p95 (end-to-end) | {self.latency_p95_ms:.1f} ms |",
            f"| Retrieval p50 | {self.retrieval_p50_ms:.1f} ms |",
            f"| Generator | `{self.generation_provider}` |",
            f"| Embedder | `{self.embedding_provider}` |",
            f"| Chunking | size={self.chunk_size}, overlap={self.chunk_overlap} |",
        ]
        return "\n".join(lines)


def load_dataset(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            row = json.loads(line)
            for key in ("question", "answer", "source"):
                if key not in row:
                    raise ValueError(f"{path}:{lineno} missing key {key!r}")
            rows.append(row)
    if not rows:
        raise ValueError(f"{path} contains no examples")
    return rows


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * pct
    lo, hi = int(idx), min(int(idx) + 1, len(ordered) - 1)
    return round(ordered[lo] + (ordered[hi] - ordered[lo]) * (idx - lo), 2)


def evaluate(pipeline: RagPipeline, dataset: list[dict], top_k: int = 3) -> EvalResult:
    rows: list[EvalRow] = []
    for ex in dataset:
        ans = pipeline.ask(ex["question"], top_k=top_k)
        retrieved = [c.source for c in ans.citations]
        rank = None
        for i, src in enumerate(retrieved, 1):
            if src == ex["source"]:
                rank = i
                break
        rows.append(
            EvalRow(
                question=ex["question"],
                expected_source=ex["source"],
                expected_answer=ex["answer"],
                retrieved=retrieved,
                rank=rank,
                answer=ans.answer,
                answer_match=ex["answer"].lower() in ans.answer.lower(),
                latency_ms=ans.latency_ms,
                retrieval_ms=ans.retrieval_ms,
            )
        )
    n = len(rows)
    latencies = [r.latency_ms for r in rows]
    s = pipeline.settings
    return EvalResult(
        n=n,
        top_k=top_k,
        hit_at_1=round(sum(1 for r in rows if r.rank == 1) / n, 4),
        hit_at_3=round(sum(1 for r in rows if r.rank is not None and r.rank <= 3) / n, 4),
        mrr=round(sum(1 / r.rank for r in rows if r.rank) / n, 4),
        answer_match_rate=round(sum(1 for r in rows if r.answer_match) / n, 4),
        latency_p50_ms=_percentile(latencies, 0.5),
        latency_p95_ms=_percentile(latencies, 0.95),
        retrieval_p50_ms=round(statistics.median(r.retrieval_ms for r in rows), 2),
        generation_provider=pipeline.generator.name,
        embedding_provider=pipeline.embedder.name,
        chunk_size=s.chunk_size,
        chunk_overlap=s.chunk_overlap,
        timestamp=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        machine=f"{platform.system()} {platform.machine()}, CPU only",
        rows=rows,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate retrieval and answer quality.")
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--out", type=Path, default=Path("evals/results"))
    args = parser.parse_args(argv)

    dataset = load_dataset(args.dataset)
    pipeline = RagPipeline(get_settings())
    if pipeline.store.count == 0:
        print(
            "error: vector store is empty; run `python -m rag_eval.ingest ./docs` first",
            file=sys.stderr,
        )
        return 2
    warm = pipeline.warmup()  # exclude one-off model load from the latency numbers
    print(f"model warm-up: {warm:.1f}s (excluded from latency metrics)")
    result = evaluate(pipeline, dataset, top_k=args.top_k)

    args.out.mkdir(parents=True, exist_ok=True)
    stamp = result.timestamp.replace(":", "").replace("-", "")
    out_json = args.out / f"eval-{stamp}.json"
    out_json.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")
    latest = args.out / "latest.json"
    latest.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")

    print(f"\nEvaluation run {result.timestamp} ({result.machine})\n")
    print(result.markdown_table())
    misses = [r for r in result.rows if r.rank != 1]
    if misses:
        print("\nQuestions whose expected source was not ranked first:")
        for r in misses:
            print(
                f"  - rank={r.rank}  {r.question!r}  expected={r.expected_source}  "
                f"got={r.retrieved[:3]}"
            )
    print(f"\nWrote {out_json} and {latest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
