"""Types."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field


class RetrieverName(StrEnum):
    BM25 = "bm25"
    DENSE = "dense"
    HYBRID = "hybrid"


class PipelineName(StrEnum):
    BM25_ONLY = "bm25_only"
    DENSE_ONLY = "dense_only"
    HYBRID = "hybrid"
    HYBRID_RERANK = "hybrid_rerank"


class DataSpec(BaseModel):
    n_docs: int = Field(default=1_200_000, ge=10)
    n_queries: int = Field(default=2_500, ge=2)
    n_categories: int = Field(default=12, ge=2)
    seed: int = 89


class Document(BaseModel):
    doc_id: int
    title: str
    text: str
    category: str
    company: str
    year: int


class Query(BaseModel):
    query_id: int
    text: str
    relevant_doc_ids: list[int]  # ground truth
    category: str
    answer_must_mention: list[str]  # tokens that should appear in a faithful answer


class RetrievalResult(BaseModel):
    query_id: int
    doc_ids: list[int]
    scores: list[float]


class GenerationResult(BaseModel):
    query_id: int
    answer: str
    cited_doc_ids: list[int]


class JudgeScore(BaseModel):
    faithfulness: float = Field(..., ge=0, le=1)
    answer_relevance: float = Field(..., ge=0, le=1)
    context_precision: float = Field(..., ge=0, le=1)


class PipelineResult(BaseModel):
    pipeline: PipelineName
    n_queries: int
    recall_at_5: float = Field(..., ge=0, le=1)
    recall_at_20: float = Field(..., ge=0, le=1)
    mrr_at_10: float = Field(..., ge=0, le=1)
    judge_faithfulness: float = Field(..., ge=0, le=1)
    judge_answer_relevance: float = Field(..., ge=0, le=1)
    judge_context_precision: float = Field(..., ge=0, le=1)
    avg_latency_ms: float = Field(..., ge=0)
