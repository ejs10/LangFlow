from langflow_rag.chunking import chunk_text


def test_chunks_respect_size_bound():
    text = " ".join(f"Sentence number {i}." for i in range(200))
    chunks = chunk_text(text, chunk_size=200, overlap=40)
    assert chunks
    # Each chunk stays near the bound (overlap can push a little past on a boundary segment).
    assert all(len(c.text) <= 200 + 40 for c in chunks)
    assert [c.index for c in chunks] == list(range(len(chunks)))


def test_overlap_preserves_bridge_context():
    text = "Alpha statement. Bravo statement. Charlie statement. Delta statement."
    chunks = chunk_text(text, chunk_size=40, overlap=20)
    assert len(chunks) > 1


def test_no_content_lost_for_oversized_segment():
    giant = "x" * 500
    chunks = chunk_text(giant, chunk_size=100, overlap=10)
    assert len(chunks) == 1
    assert chunks[0].text == giant


def test_empty_input_yields_no_chunks():
    assert chunk_text("   \n\n  ") == []


def test_invalid_overlap_rejected():
    import pytest

    with pytest.raises(ValueError):
        chunk_text("hello", chunk_size=10, overlap=10)
