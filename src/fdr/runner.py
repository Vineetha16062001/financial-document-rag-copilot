"""End-to-end runner."""

from __future__ import annotations

import json
import time
from pathlib import Path

from fdr.bench.metrics import mean, mrr_at_k, recall_at_k
from fdr.data.generate import generate
from fdr.gen.llm_client import LLMClient, MockLLMClient
from fdr.gen.pipeline import build_pipelines
from fdr.judge.council import judge
from fdr.types import DataSpec, PipelineResult
from fdr.viz.charts import (
    faithfulness_distribution,
    judge_radar,
    latency_bars,
    mrr_bars,
    precision_vs_recall_scatter,
    recall_bars,
)


def run(
    out_dir: Path,
    n_docs: int = 1_200_000,
    n_queries: int = 2_500,
    seed: int = 89,
    llm: LLMClient | None = None,
) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    figs = Path("results/figures")
    llm = llm or MockLLMClient()
    spec = DataSpec(n_docs=n_docs, n_queries=n_queries, seed=seed)
    corpus = generate(spec)
    pipelines = build_pipelines(corpus.docs, llm=llm)
    rows: list[PipelineResult] = []
    per_query_faith: dict[str, list[float]] = {}

    for name, pipe in pipelines.items():
        r5s: list[float] = []
        r20s: list[float] = []
        mrrs: list[float] = []
        faiths: list[float] = []
        rels: list[float] = []
        precs: list[float] = []
        lats: list[float] = []
        for q in corpus.queries:
            t0 = time.perf_counter()
            ret = pipe.retrieve(q, top_k=20)
            gen = pipe.generate(q, ret, n_context=5)
            lat = (time.perf_counter() - t0) * 1000
            r5s.append(recall_at_k(q, ret, 5))
            r20s.append(recall_at_k(q, ret, 20))
            mrrs.append(mrr_at_k(q, ret, 10))
            js = judge(q, gen, pipe.docs, llm)
            faiths.append(js.faithfulness)
            rels.append(js.answer_relevance)
            precs.append(js.context_precision)
            lats.append(lat)
        per_query_faith[name.value] = faiths
        rows.append(
            PipelineResult(
                pipeline=name,
                n_queries=len(corpus.queries),
                recall_at_5=mean(r5s),
                recall_at_20=mean(r20s),
                mrr_at_10=mean(mrrs),
                judge_faithfulness=mean(faiths),
                judge_answer_relevance=mean(rels),
                judge_context_precision=mean(precs),
                avg_latency_ms=mean(lats),
            )
        )

    recall_bars(rows, figs / "recall.png")
    mrr_bars(rows, figs / "mrr.png")
    judge_radar(rows, figs / "judge_radar.png")
    latency_bars(rows, figs / "latency.png")
    faithfulness_distribution(per_query_faith, figs / "faithfulness_dist.png")
    precision_vs_recall_scatter(rows, figs / "precision_recall.png")

    summary: dict[str, object] = {
        "n_docs": len(corpus.docs),
        "n_queries": len(corpus.queries),
        "results": [r.model_dump() for r in rows],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary
