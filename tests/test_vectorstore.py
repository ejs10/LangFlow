import numpy as np

from langflow_rag.embeddings import HashingEmbedder
from langflow_rag.vectorstore import VectorStore


def _populate() -> tuple[VectorStore, HashingEmbedder]:
    embedder = HashingEmbedder(dim=128)
    store = VectorStore(dim=128)
    texts = [
        "Python is a popular programming language for data science.",
        "The Eiffel Tower is located in Paris, France.",
        "Neural networks are a class of machine learning models.",
    ]
    meta = [{"source": "doc.txt", "chunk_index": str(i)} for i in range(len(texts))]
    store.add(texts, embedder.embed(texts), meta)
    return store, embedder


def test_search_returns_most_similar_first():
    store, embedder = _populate()
    query = embedder.embed(["machine learning neural network models"])[0]
    results = store.search(query, top_k=3)
    assert results[0].text.startswith("Neural networks")
    assert results[0].score >= results[1].score >= results[2].score


def test_source_filter():
    embedder = HashingEmbedder(dim=64)
    store = VectorStore(dim=64)
    store.add(["from a"], embedder.embed(["from a"]), [{"source": "a.txt", "chunk_index": "0"}])
    store.add(["from b"], embedder.embed(["from b"]), [{"source": "b.txt", "chunk_index": "0"}])
    results = store.search(embedder.embed(["from"])[0], top_k=5, source="b.txt")
    assert len(results) == 1
    assert results[0].metadata["source"] == "b.txt"


def test_persistence_round_trip(tmp_path):
    store, embedder = _populate()
    path = tmp_path / "store.json"
    store.save(path)
    loaded = VectorStore.load(path)
    assert len(loaded) == len(store)
    q = embedder.embed(["Paris France Eiffel"])[0]
    assert loaded.search(q, top_k=1)[0].metadata["source"] == "doc.txt"


def test_load_or_create_dim_mismatch(tmp_path):
    import pytest

    store = VectorStore(dim=64)
    path = tmp_path / "store.json"
    store.save(path)
    with pytest.raises(ValueError):
        VectorStore.load_or_create(path, dim=128)


def test_empty_store_search_is_safe():
    store = VectorStore(dim=32)
    assert store.search(np.zeros(32, dtype=np.float32), top_k=5) == []
