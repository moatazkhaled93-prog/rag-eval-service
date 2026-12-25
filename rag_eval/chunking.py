"""Deterministic character-window chunking with paragraph-aware boundaries."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    text: str
    index: int
    start: int  # character offset into the original document
    end: int


def _find_break(text: str, target: int, window: int) -> int:
    """Return a cut position at or before `target`, preferring paragraph/sentence boundaries.

    Searches backwards from `target` within `window` characters for "\\n\\n", then "\\n",
    then ". ". Falls back to `target` itself so we never produce an empty chunk.
    """
    lo = max(0, target - window)
    for sep in ("\n\n", "\n", ". "):
        pos = text.rfind(sep, lo, target)
        if pos != -1:
            return pos + len(sep)
    return target


def chunk_text(text: str, chunk_size: int = 600, chunk_overlap: int = 100) -> list[Chunk]:
    """Split `text` into overlapping chunks of roughly `chunk_size` characters.

    - Boundaries snap to paragraph / line / sentence ends when one exists in the last
      third of the window, so chunks rarely cut a sentence in half.
    - Consecutive chunks overlap by about `chunk_overlap` characters so facts that straddle
      a boundary are still retrievable.
    - Whitespace-only chunks are dropped; offsets refer to the original string.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size")

    text = text.replace("\r\n", "\n")
    n = len(text)
    chunks: list[Chunk] = []
    start = 0
    while start < n:
        target = min(n, start + chunk_size)
        end = target if target == n else _find_break(text, target, chunk_size // 3)
        if end <= start:  # safety: always advance
            end = target
        piece = text[start:end]
        if piece.strip():
            chunks.append(Chunk(text=piece.strip(), index=len(chunks), start=start, end=end))
        if end >= n:
            break
        next_start = end - chunk_overlap
        start = next_start if next_start > start else end
    return chunks
