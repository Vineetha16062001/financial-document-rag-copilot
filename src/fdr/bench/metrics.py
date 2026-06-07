"""Retrieval and generation metrics."""

from __future__ import annotations

import numpy as np

from fdr.types import Query, RetrievalResult


def recall_at_k(query: Query, retrieved: RetrievalResult, k: int) -> float:
    if not query.relevant_doc_ids:
        return 0.0
    top_k = set(retrieved.doc_ids[:k])
    hits = sum(1 for d in query.relevant_doc_ids if d in top_k)
    return hits / len(query.relevant_doc_ids)


def mrr_at_k(query: Query, retrieved: RetrievalResult, k: int) -> float:
    rel = set(query.relevant_doc_ids)
    for r, d in enumerate(retrieved.doc_ids[:k], start=1):
        if d in rel:
            return 1.0 / r
    return 0.0


def mean(xs: list[float]) -> float:
    return float(np.mean(xs)) if xs else 0.0
