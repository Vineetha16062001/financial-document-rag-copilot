from __future__ import annotations

from fdr.data.generate import generate
from fdr.rerank.cross_encoder import rerank
from fdr.retrieval.bm25 import BM25Index
from fdr.types import DataSpec


def test_rerank_returns_subset() -> None:
    c = generate(DataSpec(n_docs=120, n_queries=10, seed=3))
    bm = BM25Index()
    bm.fit(c.docs)
    docs = {d.doc_id: d for d in c.docs}
    cands = bm.query(c.queries[0].text, top_k=30)
    out = rerank(c.queries[0].text, cands, docs, bm.idf, top_k=10)
    assert len(out) <= 10
    cand_set = {d for d, _ in cands}
    assert all(d in cand_set for d, _ in out)
