"""LangFlow RAG — a production-oriented Retrieval-Augmented Generation pipeline built on Claude."""

from .config import Settings
from .pipeline import RAGPipeline, QueryResult
from .schemas import RAGAnswer, Citation, RetrievedChunk

__version__ = "0.1.0"

__all__ = [
    "Settings",
    "RAGPipeline",
    "QueryResult",
    "RAGAnswer",
    "Citation",
    "RetrievedChunk",
    "__version__",
]
