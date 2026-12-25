"""Pluggable answer generators.

Providers:
  - extractive: offline fallback. Ranks sentences from the retrieved chunks by lexical
    overlap with the question and returns the best ones with [n] citation markers.
  - ollama:     local LLM via the Ollama HTTP API (used only if the host is reachable and
    the configured model is present).
  - openai:     chat completion via plain HTTP (used only if OPENAI_API_KEY is set).

`select_generator` implements the "auto" policy and never raises for a missing provider:
it always falls back to extractive so the pipeline works offline.
"""

from __future__ import annotations

import logging
import os
import re
from abc import ABC, abstractmethod

import httpx

from .config import Settings, get_settings
from .store import Hit

log = logging.getLogger(__name__)

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for", "from",
    "how", "i", "if", "in", "is", "it", "its", "many", "much", "of", "on", "or", "our",
    "should", "that", "the", "there", "this", "to", "we", "what", "when", "where", "which",
    "who", "why", "will", "with", "you", "your",
}  # fmt: skip

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


def _tokens(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9][a-z0-9\-']*", text.lower())
    return {w for w in words if w not in _STOPWORDS and len(w) > 1}


def _units(text: str) -> list[str]:
    """Split chunk text into quotable units: sentences, or single table rows.

    Markdown in the corpus is hard-wrapped, so lines inside a paragraph are joined back
    together before sentence splitting. Headings and table separator rows are dropped. Units
    that start with a lowercase letter are usually the tail of a sentence cut by the chunk
    window and are skipped as well.
    """
    units: list[str] = []
    paragraph: list[str] = []

    def flush() -> None:
        if paragraph:
            units.extend(s.strip() for s in _SENTENCE_RE.split(" ".join(paragraph)))
            paragraph.clear()

    for raw in text.split("\n"):
        line = raw.strip()
        if not line or line.startswith("#"):
            flush()
            continue
        if line.startswith("|"):
            flush()
            cells = [c.strip() for c in line.strip("|").split("|")]
            if any(c and not set(c) <= set("-: ") for c in cells):
                units.append(" | ".join(cells))
            continue
        paragraph.append(line.lstrip("-* ").strip())
    flush()
    out = []
    for u in units:
        is_row = "|" in u
        if (not is_row and len(u) < 15) or (not is_row and u[0].islower()):
            continue
        out.append(u)
    return out


def _context_block(hits: list[Hit]) -> str:
    return "\n\n".join(f"[{i + 1}] ({h.source}#{h.chunk})\n{h.text}" for i, h in enumerate(hits))


class Generator(ABC):
    name: str

    @abstractmethod
    def generate(self, question: str, hits: list[Hit]) -> str: ...


class ExtractiveGenerator(Generator):
    name = "extractive"

    def __init__(self, max_sentences: int = 3) -> None:
        self.max_sentences = max_sentences

    def generate(self, question: str, hits: list[Hit]) -> str:
        if not hits:
            return "I could not find anything relevant in the indexed documents."
        q = _tokens(question)
        scored: list[tuple[float, int, str]] = []
        for i, hit in enumerate(hits):
            for sent in _units(hit.text):
                overlap = len(q & _tokens(sent))
                # Lexical overlap first, then prefer sentences from higher-ranked chunks.
                score = overlap + hit.score * 0.5 - i * 0.01
                scored.append((score, i, sent))
        if not scored:
            return f"{hits[0].text.strip()} [1]"
        scored.sort(key=lambda t: -t[0])
        chosen: list[tuple[int, str]] = []
        seen: set[str] = set()
        for _, i, sent in scored:
            key = sent.lower()
            if key in seen:
                continue
            seen.add(key)
            chosen.append((i, sent))
            if len(chosen) >= self.max_sentences:
                break
        return " ".join(f"{sent} [{i + 1}]" for i, sent in chosen)


_SYSTEM_PROMPT = (
    "You answer questions strictly from the provided context. Be concise (1-3 sentences). "
    "Cite the context items you used with their bracket numbers, e.g. [1]. "
    "If the context does not contain the answer, say so."
)


def _user_prompt(question: str, hits: list[Hit]) -> str:
    return f"Context:\n{_context_block(hits)}\n\nQuestion: {question}\nAnswer:"


class OllamaGenerator(Generator):
    def __init__(self, host: str, model: str, timeout: float = 30.0) -> None:
        self.name = f"ollama:{model}"
        self._host = host.rstrip("/")
        self._model = model
        self._timeout = timeout

    @staticmethod
    def is_available(host: str, model: str, timeout: float = 1.5) -> bool:
        """True if the Ollama host answers and has `model` pulled."""
        try:
            r = httpx.get(f"{host.rstrip('/')}/api/tags", timeout=timeout)
            r.raise_for_status()
            names = {m.get("name", "") for m in r.json().get("models", [])}
        except Exception as exc:  # noqa: BLE001 - any failure means "not available"
            log.info("Ollama not available at %s: %s", host, exc)
            return False
        ok = any(n == model or n.split(":")[0] == model for n in names)
        if not ok:
            log.info("Ollama reachable but model %r not pulled (have: %s)", model, sorted(names))
        return ok

    def generate(self, question: str, hits: list[Hit]) -> str:
        r = httpx.post(
            f"{self._host}/api/chat",
            json={
                "model": self._model,
                "stream": False,
                "messages": [
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    {"role": "user", "content": _user_prompt(question, hits)},
                ],
            },
            timeout=self._timeout,
        )
        r.raise_for_status()
        return r.json()["message"]["content"].strip()


class OpenAIGenerator(Generator):
    def __init__(self, api_key: str, model: str, timeout: float = 30.0) -> None:
        self.name = f"openai:{model}"
        self._key = api_key
        self._model = model
        self._timeout = timeout
        self._base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")

    def generate(self, question: str, hits: list[Hit]) -> str:
        r = httpx.post(
            f"{self._base}/chat/completions",
            headers={"Authorization": f"Bearer {self._key}"},
            json={
                "model": self._model,
                "temperature": 0,
                "messages": [
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    {"role": "user", "content": _user_prompt(question, hits)},
                ],
            },
            timeout=self._timeout,
        )
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"].strip()


def select_generator(settings: Settings | None = None) -> Generator:
    """Pick a generator according to RAG_GENERATION_PROVIDER.

    "auto" tries openai (if key), then ollama (if reachable with the model), then extractive.
    An explicit provider that is not usable falls back to extractive with a warning rather
    than failing, so the service always starts.
    """
    s = settings or get_settings()
    choice = s.generation_provider.lower()
    order = ["openai", "ollama", "extractive"] if choice == "auto" else [choice, "extractive"]
    for name in order:
        if name == "openai" and s.openai_api_key:
            return OpenAIGenerator(s.openai_api_key, s.openai_chat_model, s.generation_timeout)
        if name == "ollama" and OllamaGenerator.is_available(s.ollama_host, s.ollama_model):
            return OllamaGenerator(s.ollama_host, s.ollama_model, s.generation_timeout)
        if name == "extractive":
            if choice not in ("auto", "extractive"):
                log.warning("Generator %r not usable; falling back to extractive", choice)
            return ExtractiveGenerator()
    return ExtractiveGenerator()
