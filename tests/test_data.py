from __future__ import annotations

import pytest

from fdr.data.generate import generate
from fdr.types import DataSpec


@pytest.mark.parametrize("seed", [11, 17])
def test_deterministic(seed: int) -> None:
    a = generate(DataSpec(n_docs=80, n_queries=20, seed=seed))
    b = generate(DataSpec(n_docs=80, n_queries=20, seed=seed))
    assert a.docs[0].title == b.docs[0].title
    assert a.queries[0].text == b.queries[0].text


def test_queries_have_relevant_docs() -> None:
    c = generate(DataSpec(n_docs=200, n_queries=30, seed=3))
    for q in c.queries:
        assert len(q.relevant_doc_ids) >= 1


def test_doc_id_unique() -> None:
    c = generate(DataSpec(n_docs=120, n_queries=10, seed=5))
    assert len({d.doc_id for d in c.docs}) == 120
