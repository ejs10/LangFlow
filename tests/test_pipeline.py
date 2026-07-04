"""End-to-end pipeline tests that run fully offline.

Retrieval is exercised for real (chunk -> embed -> store -> rerank). Generation is exercised
against a stub Claude client so no API key or network is required.
"""

from langflow_rag.config import Settings
from langflow_rag.pipeline import RAGPipeline
from langflow_rag.schemas import Citation, RAGAnswer

SAMPLE = """\
LangFlow is a retrieval-augmented generation toolkit. It chunks documents, embeds them, and
stores the vectors for semantic search.

Reranking uses a BM25 lexical score to reorder dense-retrieval candidates. This hybrid
approach improves precision on keyword-heavy queries.

Generation is handled by Claude, which returns a structured, cited answer validated against
a JSON schema.
"""


class StubClient:
    """A fake ClaudeClient that echoes retrieval into a valid RAGAnswer."""

    available = True

    def answer(self, system: str, user: str) -> RAGAnswer:
        assert "Context passages" in user
        return RAGAnswer(
            answer="Reranking uses BM25 to reorder candidates.",
            citations=[Citation(source_id="sample.txt#1", quote="Reranking uses a BM25 lexical score")],
            confidence="high",
            used_context=True,
        )


def _pipeline(tmp_path, client=None) -> RAGPipeline:
    settings = Settings(
        store_path=tmp_path / "store.json",
        embedding_dim=256,
        top_k=2,
        anthropic_api_key=None,
    )
    return RAGPipeline(settings, client=client or StubClient())


def test_ingest_and_retrieve(tmp_path):
    pipeline = _pipeline(tmp_path)
    added = pipeline.ingest_text(SAMPLE, source="sample.txt")
    assert added > 0
    chunks = pipeline.retrieve("What does reranking use?")
    assert chunks
    assert any("BM25" in c.text for c in chunks)
    assert len(chunks) <= pipeline.settings.top_k


def test_query_with_generation(tmp_path):
    pipeline = _pipeline(tmp_path)
    pipeline.ingest_text(SAMPLE, source="sample.txt")
    result = pipeline.query("How does reranking work?")
    assert result.answer is not None
    assert result.answer.used_context is True
    assert result.answer.citations
    assert result.chunks


def test_query_without_client_returns_retrieval_only(tmp_path):
    class Offline:
        available = False

    pipeline = _pipeline(tmp_path, client=Offline())
    pipeline.ingest_text(SAMPLE, source="sample.txt")
    result = pipeline.query("How does generation work?")
    assert result.answer is None
    assert result.chunks  # retrieval still works


def test_persistence_survives_reload(tmp_path):
    pipeline = _pipeline(tmp_path)
    pipeline.ingest_text(SAMPLE, source="sample.txt")
    pipeline.persist()

    reloaded = _pipeline(tmp_path)
    assert len(reloaded.store) == len(pipeline.store)
    assert reloaded.retrieve("structured cited answer")
