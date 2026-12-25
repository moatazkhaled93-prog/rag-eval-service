import pytest

from rag_eval.chunking import chunk_text


def test_short_text_is_single_chunk():
    chunks = chunk_text("hello world", chunk_size=100, chunk_overlap=10)
    assert len(chunks) == 1
    assert chunks[0].text == "hello world"
    assert chunks[0].index == 0
    assert (chunks[0].start, chunks[0].end) == (0, 11)


def test_empty_or_whitespace_yields_nothing():
    assert chunk_text("", 100, 10) == []
    assert chunk_text("   \n\n  ", 100, 10) == []


def test_chunks_respect_size_and_cover_text():
    text = " ".join(f"word{i}" for i in range(500))
    chunks = chunk_text(text, chunk_size=200, chunk_overlap=40)
    assert len(chunks) > 1
    assert all(len(c.text) <= 200 for c in chunks)
    assert chunks[0].start == 0
    assert chunks[-1].end == len(text)
    # every original token appears in at least one chunk
    joined = " ".join(c.text for c in chunks)
    assert all(f"word{i}" in joined for i in range(500))


def test_overlap_between_consecutive_chunks():
    text = "\n".join(f"Line number {i} of the sample document." for i in range(60))
    chunks = chunk_text(text, chunk_size=300, chunk_overlap=80)
    for prev, nxt in zip(chunks, chunks[1:], strict=False):
        assert nxt.start < prev.end  # windows overlap
        assert prev.end - nxt.start <= 80


def test_prefers_paragraph_boundary():
    para = "A" * 150 + "\n\n" + "B" * 150 + "\n\n" + "C" * 150
    chunks = chunk_text(para, chunk_size=200, chunk_overlap=0)
    assert chunks[0].text == "A" * 150
    assert chunks[1].text.startswith("B")


def test_indices_are_sequential():
    text = "x. " * 1000
    chunks = chunk_text(text, chunk_size=120, chunk_overlap=20)
    assert [c.index for c in chunks] == list(range(len(chunks)))


@pytest.mark.parametrize("size,overlap", [(0, 0), (100, 100), (100, 150), (50, -1)])
def test_invalid_parameters(size, overlap):
    with pytest.raises(ValueError):
        chunk_text("some text", size, overlap)


def test_hash_embedder_is_deterministic_and_normalised():
    from math import isclose, sqrt

    from rag_eval.embeddings import HashEmbedder

    e = HashEmbedder(dimension=64)
    a, b = e.embed(["Hotel nightly cap", "hotel nightly cap"])
    assert a == b
    assert isclose(sqrt(sum(x * x for x in a)), 1.0, rel_tol=1e-9)
    assert e.embed([""])[0] == [0.0] * 64
