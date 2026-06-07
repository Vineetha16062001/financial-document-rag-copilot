"""Six chart families."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from fdr.types import PipelineResult


def _save(fig: Figure, out: Path) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return out


def recall_bars(rows: list[PipelineResult], out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(rows))
    w = 0.35
    ax.bar(x - w / 2, [r.recall_at_5 for r in rows], w, label="recall@5", color="#118AB2")
    ax.bar(x + w / 2, [r.recall_at_20 for r in rows], w, label="recall@20", color="#EF476F")
    ax.set_xticks(x)
    ax.set_xticklabels([r.pipeline.value for r in rows], rotation=15, ha="right")
    ax.set_ylabel("recall")
    ax.set_title("Retrieval recall by pipeline")
    ax.legend()
    return _save(fig, out)


def mrr_bars(rows: list[PipelineResult], out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar([r.pipeline.value for r in rows], [r.mrr_at_10 for r in rows], color="#06D6A0")
    ax.set_ylabel("MRR@10")
    ax.set_title("Mean Reciprocal Rank by pipeline")
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
    return _save(fig, out)


def judge_radar(rows: list[PipelineResult], out: Path) -> Path:
    metrics = ["faithfulness", "relevance", "context_prec"]
    angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
    angles += angles[:1]
    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw={"projection": "polar"})
    palette = plt.get_cmap("Dark2")
    for i, r in enumerate(rows):
        vals = [r.judge_faithfulness, r.judge_answer_relevance, r.judge_context_precision]
        vals += vals[:1]
        ax.plot(angles, vals, label=r.pipeline.value, color=palette(i), linewidth=2)
        ax.fill(angles, vals, alpha=0.1, color=palette(i))
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metrics)
    ax.set_ylim(0, 1)
    ax.set_title("3-judge council scores by pipeline")
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.0))
    return _save(fig, out)


def latency_bars(rows: list[PipelineResult], out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar([r.pipeline.value for r in rows], [r.avg_latency_ms for r in rows], color="#FFD166")
    ax.set_ylabel("avg latency per query (ms)")
    ax.set_title("End-to-end latency by pipeline")
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
    return _save(fig, out)


def faithfulness_distribution(per_query: dict[str, list[float]], out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    palette = plt.get_cmap("Set2")
    for i, (name, scores) in enumerate(per_query.items()):
        ax.hist(scores, bins=30, alpha=0.55, label=name, color=palette(i))
    ax.set_xlabel("faithfulness score")
    ax.set_ylabel("# queries")
    ax.set_title("Per-query faithfulness distribution")
    ax.legend()
    return _save(fig, out)


def precision_vs_recall_scatter(rows: list[PipelineResult], out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7, 6))
    palette = plt.get_cmap("tab10")
    for i, r in enumerate(rows):
        ax.scatter(
            r.recall_at_5,
            r.judge_context_precision,
            s=160,
            color=palette(i),
            label=r.pipeline.value,
        )
        ax.annotate(
            r.pipeline.value,
            (r.recall_at_5, r.judge_context_precision),
            xytext=(6, 6),
            textcoords="offset points",
            fontsize=9,
        )
    ax.set_xlabel("recall@5")
    ax.set_ylabel("context precision (judge)")
    ax.set_title("Recall-precision frontier")
    ax.grid(alpha=0.3)
    ax.legend()
    return _save(fig, out)
