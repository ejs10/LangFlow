"""Lexical reranking (BM25-style) applied over the dense-retrieval candidate set.

Dense embeddings capture semantic similarity but can miss exact-term matches; a lexical
score is a cheap, offline, complementary signal. We over-fetch with the vector store, then
reorder the shortlist by a BM25 score computed against the candidates themselves. This is a
classic hybrid-retrieval pattern and needs no extra model or API call.
"""

from __future__ import annotations

import math
import re
from collections import Counter

from .schemas import RetrievedChunk

_TOKEN = re.compile(r"[a-z0-9]+")
_K1 = 1.5
_B = 0.75


def _tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def rerank(query: str, candidates: list[RetrievedChunk], top_k: int) -> list[RetrievedChunk]:
    """Return the ``top_k`` candidates reordered by BM25 relevance to ``query``.

    The returned chunks carry the BM25 score in ``.score`` (dense scores are already baked
    into candidate selection). Ties preserve the original dense ordering.
    """
    if not candidates:
        return []

    docs = [_tokenize(c.text) for c in candidates]
    doc_lengths = [len(d) for d in docs]
    avg_len = sum(doc_lengths) / len(docs) if docs else 0.0
    n_docs = len(docs)

    # Document frequency of each term across the candidate shortlist.
    df: Counter[str] = Counter()
    for doc in docs:
        for term in set(doc):
            df[term] += 1

    query_terms = set(_tokenize(query))
    scored: list[tuple[float, int, RetrievedChunk]] = []
    for i, (doc, length) in enumerate(zip(docs, doc_lengths)):
        tf = Counter(doc)
        score = 0.0
        for term in query_terms:
            if term not in tf:
                continue
            idf = math.log(1 + (n_docs - df[term] + 0.5) / (df[term] + 0.5))
            denom = tf[term] + _K1 * (1 - _B + _B * (length / avg_len if avg_len else 0.0))
            score += idf * (tf[term] * (_K1 + 1)) / denom if denom else 0.0
        scored.append((score, i, candidates[i]))

    # Sort by BM25 desc, breaking ties by original (dense) order.
    scored.sort(key=lambda t: (-t[0], t[1]))
    result = []
    for score, _, chunk in scored[:top_k]:
        result.append(chunk.model_copy(update={"score": score}))
    return result
