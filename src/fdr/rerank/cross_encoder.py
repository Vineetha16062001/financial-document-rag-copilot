"""Lightweight pseudo-cross-encoder reranker.

Real version would call a sentence-transformers BGE/MiniLM cross-encoder. This offline
version uses a hand-rolled lexical-overlap + IDF-weighted scoring that approximates the
ranking behavior of a real cross-encoder reasonably well on this synthetic corpus.
"""

from __future__ import annotations

import math

from fdr.types import Document


def _tokens(s: str) -> list[str]:
    return [t.lower() for t in s.split() if t]


def rerank(
    query: str,
    candidates: list[tuple[int, float]],
    docs: dict[int, Document],
    idf: dict[str, float],
    top_k: int = 10,
) -> list[tuple[int, float]]:
    q_tokens = set(_tokens(query))
    rescored: list[tuple[int, float]] = []
    for doc_id, retr_score in candidates:
        doc = docs[doc_id]
        d_tokens = _tokens(doc.title + " " + doc.text)
        d_set = set(d_tokens)
        overlap = q_tokens & d_set
        score = sum(idf.get(t, 1.0) for t in overlap)
        # Bonus for title matches
        title_tokens = set(_tokens(doc.title))
        score += 2.0 * sum(idf.get(t, 1.0) for t in (q_tokens & title_tokens))
        # Position-decayed blend with retrieval score
        norm_retr = math.log1p(max(0.0, retr_score))
        rescored.append((doc_id, score + 0.3 * norm_retr))
    rescored.sort(key=lambda x: -x[1])
    return rescored[:top_k]
