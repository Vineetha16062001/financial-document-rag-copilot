from __future__ import annotations

from fdr.data.generate import generate
from fdr.retrieval.bm25 import BM25Index
from fdr.retrieval.dense import DenseIndex
from fdr.retrieval.hybrid import hybrid_query, rrf_fuse
from fdr.types import DataSpec


def _corpus():
    return generate(DataSpec(n_docs=200, n_queries=20, seed=3))


def test_bm25_returns_top_k() -> None:
    c = _corpus()
    bm = BM25Index()
    bm.fit(c.docs)
    out = bm.query(c.queries[0].text, top_k=10)
    assert len(out) <= 10
    assert all(isinstance(d, int) and isinstance(s, float) for d, s in out)


def test_dense_returns_top_k() -> None:
    c = _corpus()
    de = DenseIndex(dim=64)
    de.fit(c.docs)
    out = de.query(c.queries[0].text, top_k=10)
    assert len(out) <= 10


def test_rrf_fuse_keeps_top_items() -> None:
    a = [(1, 0.9), (2, 0.7), (3, 0.5)]
    b = [(2, 0.95), (4, 0.6)]
    fused = rrf_fuse(a, b, top_k=3)
    assert len(fused) == 3
    # doc 2 appears in both -> should rank well
    assert fused[0][0] == 2


def test_hybrid_query_returns_top_k() -> None:
    c = _corpus()
    bm = BM25Index()
    bm.fit(c.docs)
    de = DenseIndex(dim=64)
    de.fit(c.docs)
    out = hybrid_query(bm, de, c.queries[0].text, top_k=10)
    assert len(out) <= 10
