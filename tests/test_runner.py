from __future__ import annotations

from pathlib import Path

from fdr.runner import run


def test_runner_smoke_lite(tmp_path: Path) -> None:
    s = run(tmp_path / "out", n_docs=120, n_queries=12, seed=1)
    assert s["n_docs"] == 120
    assert s["n_queries"] == 12
    assert (tmp_path / "out" / "summary.json").exists()
