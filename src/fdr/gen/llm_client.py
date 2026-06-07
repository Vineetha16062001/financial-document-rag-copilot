"""LLMClient abstraction.

The default `MockLLMClient` is fully deterministic and offline; it copies salient
sentences from retrieved docs into a templated answer. Switching to a real model
requires only `RealAnthropicClient(api_key=...)` and an installed `anthropic` extra.
"""

from __future__ import annotations

import os
import re
from typing import Protocol

from fdr.types import Document


class LLMClient(Protocol):
    def generate(self, prompt: str, context_docs: list[Document]) -> str: ...
    def judge(self, prompt: str) -> float: ...


class MockLLMClient:
    def __init__(self, seed: int = 7) -> None:
        self.seed = seed

    def generate(self, prompt: str, context_docs: list[Document]) -> str:
        if not context_docs:
            return "I could not find relevant information to answer this question."
        # Extract entities from prompt
        q_tokens = set(re.findall(r"[A-Z][a-zA-Z]+|\b[a-z]+\b", prompt))
        sentences: list[str] = []
        for doc in context_docs[:3]:
            # Pick the most-relevant sentence from each doc
            for s in re.split(r"(?<=[.!?]) +", doc.text):
                s_tokens = set(re.findall(r"[A-Z][a-zA-Z]+|\b[a-z]+\b", s))
                if len(q_tokens & s_tokens) >= 2:
                    sentences.append(f"According to the {doc.category}: {s}")
                    break
        if not sentences:
            return f"Based on {len(context_docs)} retrieved docs, no specific match was found."
        return " ".join(sentences[:3])

    def judge(self, prompt: str) -> float:
        # Hash-based deterministic scoring tied to prompt; returns score in [0, 1].
        import hashlib

        h = int(hashlib.md5(prompt.encode()).hexdigest(), 16)
        return ((h % 1000) / 999.0) * 0.4 + 0.55  # bounded in [0.55, 0.95]


class RealAnthropicClient:
    def __init__(self, api_key: str | None = None, model: str = "claude-haiku-4-5") -> None:
        import anthropic

        self.client = anthropic.Anthropic(api_key=api_key or os.environ["ANTHROPIC_API_KEY"])
        self.model = model

    def generate(self, prompt: str, context_docs: list[Document]) -> str:
        ctx = "\n\n".join(f"[doc {d.doc_id}] {d.title}\n{d.text}" for d in context_docs[:5])
        msg = self.client.messages.create(
            model=self.model,
            max_tokens=400,
            messages=[{"role": "user", "content": f"{prompt}\n\nContext:\n{ctx}"}],
        )
        return msg.content[0].text  # type: ignore[no-any-return]

    def judge(self, prompt: str) -> float:
        msg = self.client.messages.create(
            model=self.model,
            max_tokens=10,
            messages=[{"role": "user", "content": prompt}],
        )
        text = msg.content[0].text
        m = re.search(r"(\d+(?:\.\d+)?)", text)
        if not m:
            return 0.5
        v = float(m.group(1))
        return max(0.0, min(1.0, v / 10.0 if v > 1 else v))
