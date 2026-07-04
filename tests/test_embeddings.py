import numpy as np

from langflow_rag.embeddings import HashingEmbedder


def test_embeddings_are_deterministic():
    embedder = HashingEmbedder(dim=128)
    a = embedder.embed(["the quick brown fox"])
    b = embedder.embed(["the quick brown fox"])
    assert np.allclose(a, b)


def test_embeddings_are_normalized():
    embedder = HashingEmbedder(dim=128)
    vecs = embedder.embed(["hello world", "another document here"])
    norms = np.linalg.norm(vecs, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)


def test_similar_text_scores_higher_than_dissimilar():
    embedder = HashingEmbedder(dim=256)
    query = embedder.embed(["machine learning models and neural networks"])[0]
    related = embedder.embed(["neural networks power modern machine learning"])[0]
    unrelated = embedder.embed(["the weather in spring is mild and pleasant"])[0]
    assert float(query @ related) > float(query @ unrelated)


def test_shape():
    embedder = HashingEmbedder(dim=64)
    assert embedder.embed(["a", "b", "c"]).shape == (3, 64)
