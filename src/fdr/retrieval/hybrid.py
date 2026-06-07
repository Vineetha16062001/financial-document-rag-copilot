"""Hybrid retriever: reciprocal-rank fusion of BM25 and dense."""

from __future__ import annotations

from fdr.retrieval.bm25 import BM25Index
from fdr.retrieval.dense import DenseIndex


def rrf_fuse(
    bm25_results: list[tuple[int, float]],
    dense_results: list[tuple[int, float]],
    k: int = 60,
    top_k: int = 50,
) -> list[tuple[int, float]]:
    scores: dict[int, float] = {}
    for r, (doc_id, _) in enumerate(bm25_results, start=1):
        scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + r)
    for r, (doc_id, _) in enumerate(dense_results, start=1):
        scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + r)
    return sorted(scores.items(), key=lambda x: -x[1])[:top_k]


def hybrid_query(
    bm25: BM25Index, dense: DenseIndex, q: str, top_k: int = 50, k_rrf: int = 60
) -> list[tuple[int, float]]:
    a = bm25.query(q, top_k=top_k)
    b = dense.query(q, top_k=top_k)
    return rrf_fuse(a, b, k=k_rrf, top_k=top_k)
