"""Typer CLI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import typer
from rich.console import Console

from fdr.gen.llm_client import LLMClient, MockLLMClient, RealAnthropicClient
from fdr.runner import run

app = typer.Typer(no_args_is_help=True, help="Financial-document RAG copilot.")
console = Console()


@app.command()
def info() -> None:
    console.print("financial-document-rag-copilot: see `fdr bench --help`.")


@app.command()
def bench(
    out_dir: Path = typer.Option(Path("runs/latest")),
    n_docs: int = typer.Option(1_200_000),
    n_queries: int = typer.Option(2_500),
    real_llm: bool = typer.Option(False, help="Use real Anthropic API (needs key + extra)."),
    seed: int = typer.Option(89),
) -> None:
    llm: LLMClient = RealAnthropicClient() if real_llm else MockLLMClient()
    res = run(out_dir, n_docs=n_docs, n_queries=n_queries, seed=seed, llm=llm)
    rows = cast(list[dict[str, Any]], res["results"])
    console.print_json(
        json.dumps(
            {
                "n_docs": res["n_docs"],
                "n_queries": res["n_queries"],
                "n_pipelines": len(rows),
            },
            default=str,
        )
    )


if __name__ == "__main__":
    app()
