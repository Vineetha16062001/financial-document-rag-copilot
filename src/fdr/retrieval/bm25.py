"""Hand-rolled BM25 retriever."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from fdr.types import Document


def _tokenize(text: str) -> list[str]:
    return [t.lower() for t in text.split() if t]


@dataclass
class BM25Index:
    inverted: dict[str, list[tuple[int, int]]] = field(default_factory=lambda: defaultdict(list))
    doc_len: dict[int, int] = field(default_factory=dict)
    avg_doc_len: float = 0.0
    n_docs: int = 0
    idf: dict[str, float] = field(default_factory=dict)
    k1: float = 1.5
    b: float = 0.75

    def fit(self, docs: list[Document]) -> None:
        self.n_docs = len(docs)
        total_len = 0
        df: dict[str, int] = defaultdict(int)
        for doc in docs:
            tokens = _tokenize(doc.title + " " + doc.text)
            self.doc_len[doc.doc_id] = len(tokens)
            total_len += len(tokens)
            seen = set()
            counts = Counter(tokens)
            for tok, c in counts.items():
                self.inverted[tok].append((doc.doc_id, c))
                if tok not in seen:
                    df[tok] += 1
                    seen.add(tok)
        self.avg_doc_len = total_len / max(1, self.n_docs)
        for tok, n in df.items():
            self.idf[tok] = math.log((self.n_docs - n + 0.5) / (n + 0.5) + 1)

    def query(self, q: str, top_k: int = 50) -> list[tuple[int, float]]:
        tokens = _tokenize(q)
        scores: dict[int, float] = defaultdict(float)
        for tok in tokens:
            postings = self.inverted.get(tok, [])
            if not postings:
                continue
            idf = self.idf.get(tok, 0.0)
            for doc_id, tf in postings:
                dl = self.doc_len[doc_id]
                num = tf * (self.k1 + 1)
                denom = tf + self.k1 * (1 - self.b + self.b * dl / max(1, self.avg_doc_len))
                scores[doc_id] += idf * num / denom
        ranked = sorted(scores.items(), key=lambda x: -x[1])[:top_k]
        return ranked
