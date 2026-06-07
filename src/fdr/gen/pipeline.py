"""End-to-end RAG pipeline."""

from __future__ import annotations

from dataclasses import dataclass

from fdr.gen.llm_client import LLMClient, MockLLMClient
from fdr.rerank.cross_encoder import rerank
from fdr.retrieval.bm25 import BM25Index
from fdr.retrieval.dense import DenseIndex
from fdr.retrieval.hybrid import hybrid_query
from fdr.types import Document, GenerationResult, PipelineName, Query, RetrievalResult


@dataclass
class RagPipeline:
    pipeline: PipelineName
    docs: dict[int, Document]
    bm25: BM25Index
    dense: DenseIndex
    llm: LLMClient

    def retrieve(self, q: Query, top_k: int = 20) -> RetrievalResult:
        if self.pipeline == PipelineName.BM25_ONLY:
            results = self.bm25.query(q.text, top_k=top_k)
        elif self.pipeline == PipelineName.DENSE_ONLY:
            results = self.dense.query(q.text, top_k=top_k)
        elif self.pipeline == PipelineName.HYBRID:
            results = hybrid_query(self.bm25, self.dense, q.text, top_k=top_k)
        else:  # HYBRID_RERANK
            hyb = hybrid_query(self.bm25, self.dense, q.text, top_k=top_k * 3)
            results = rerank(q.text, hyb, self.docs, self.bm25.idf, top_k=top_k)
        return RetrievalResult(
            query_id=q.query_id,
            doc_ids=[d for d, _ in results],
            scores=[s for _, s in results],
        )

    def generate(self, q: Query, r: RetrievalResult, n_context: int = 5) -> GenerationResult:
        ctx = [self.docs[d] for d in r.doc_ids[:n_context]]
        answer = self.llm.generate(q.text, ctx)
        return GenerationResult(
            query_id=q.query_id, answer=answer, cited_doc_ids=r.doc_ids[:n_context]
        )


def build_pipelines(
    docs: list[Document], llm: LLMClient | None = None
) -> dict[PipelineName, RagPipeline]:
    bm25 = BM25Index()
    bm25.fit(docs)
    dense = DenseIndex(dim=128)
    dense.fit(docs)
    doc_map = {d.doc_id: d for d in docs}
    llm = llm or MockLLMClient()
    return {
        p: RagPipeline(pipeline=p, docs=doc_map, bm25=bm25, dense=dense, llm=llm)
        for p in PipelineName
    }
