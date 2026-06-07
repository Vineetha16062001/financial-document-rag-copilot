"""Dense retriever using a deterministic hashing-based embedding (offline)."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np

from fdr.types import Document


def _hash_embed(text: str, dim: int = 128, seed: int = 41) -> np.ndarray:
    """Hash-trick embedding: sign-hashed bag of subwords, projected to `dim`."""
    vec = np.zeros(dim, dtype="float32")
    for tok in text.lower().split():
        h = int(hashlib.md5(f"{seed}:{tok}".encode()).hexdigest(), 16)
        idx = h % dim
        sign = 1.0 if (h >> 32) & 1 else -1.0
        vec[idx] += sign
    n = np.linalg.norm(vec)
    if n > 0:
        vec /= n
    return vec


@dataclass
class DenseIndex:
    dim: int = 128
    seed: int = 41
    matrix: np.ndarray = field(default_factory=lambda: np.zeros((0, 128), dtype="float32"))
    doc_ids: list[int] = field(default_factory=list)

    def fit(self, docs: list[Document]) -> None:
        embs = np.stack([_hash_embed(d.title + " " + d.text, self.dim, self.seed) for d in docs])
        self.matrix = embs
        self.doc_ids = [d.doc_id for d in docs]

    def query(self, q: str, top_k: int = 50) -> list[tuple[int, float]]:
        qe = _hash_embed(q, self.dim, self.seed)
        scores = self.matrix @ qe
        idx = np.argpartition(-scores, min(top_k, len(scores) - 1))[:top_k]
        idx = idx[np.argsort(-scores[idx])]
        return [(self.doc_ids[int(i)], float(scores[int(i)])) for i in idx]
