from __future__ import annotations

from fdr.data.generate import generate
from fdr.gen.llm_client import MockLLMClient
from fdr.gen.pipeline import build_pipelines
from fdr.judge.council import judge
from fdr.types import DataSpec, PipelineName


def test_judge_returns_three_scores_in_range() -> None:
    c = generate(DataSpec(n_docs=80, n_queries=10, seed=3))
    pipes = build_pipelines(c.docs, llm=MockLLMClient())
    pipe = pipes[PipelineName.HYBRID_RERANK]
    q = c.queries[0]
    ret = pipe.retrieve(q, top_k=10)
    gen = pipe.generate(q, ret)
    js = judge(q, gen, pipe.docs, pipe.llm)
    assert 0.0 <= js.faithfulness <= 1.0
    assert 0.0 <= js.answer_relevance <= 1.0
    assert 0.0 <= js.context_precision <= 1.0


def test_mock_llm_deterministic() -> None:
    llm = MockLLMClient(seed=7)
    s1 = llm.judge("test prompt")
    s2 = llm.judge("test prompt")
    assert s1 == s2
