"""Generate a synthetic financial-document corpus with ground-truth relevance."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fdr.types import DataSpec, Document, Query

CATEGORIES = [
    "10-K annual report",
    "10-Q quarterly report",
    "8-K material event",
    "earnings call transcript",
    "credit-rating action",
    "S-1 prospectus",
    "DEF 14A proxy",
    "FOMC statement",
    "ECB monetary policy",
    "bank stress test",
    "sustainability report",
    "investor presentation",
]
COMPANIES = [
    "Acme Corp",
    "BlueRiver Capital",
    "CertCom Inc",
    "DeltaBank",
    "EvergreenEnergy",
    "FoundryLogic",
    "GraniteAuto",
    "HarborTrust",
    "IronOak Pharma",
    "JadeFinance",
    "KestrelMedia",
    "LumenTransport",
    "MeridianHotels",
    "NovaGrid",
    "OakridgeMfg",
    "PacificAir",
]
TOPIC_PHRASES = {
    "revenue": ["total revenue", "net sales", "gross billings"],
    "margin": ["gross margin", "operating margin", "EBITDA margin"],
    "debt": ["long-term debt", "credit facility drawdown", "senior notes"],
    "risk": ["material adverse change", "going concern", "covenant compliance"],
    "guidance": ["full-year guidance", "next-quarter outlook", "raised expectations"],
    "buyback": ["share-repurchase authorization", "open-market buyback", "tender offer"],
    "dividend": ["quarterly dividend", "special dividend", "ex-dividend date"],
    "acquisition": ["definitive agreement", "all-cash acquisition", "purchase consideration"],
}


def _make_text(rng: np.random.Generator, company: str, topic: str, year: int) -> str:
    phrases = TOPIC_PHRASES[topic]
    n_sentences = int(rng.integers(5, 12))
    sentences = []
    company_token = company.replace(" ", "")  # so token-level BM25 picks up the entity
    for _ in range(n_sentences):
        p = rng.choice(phrases)
        n = rng.integers(5, 200)
        unit = rng.choice(["million", "billion"])
        sentences.append(
            f"In {year} {company_token} {company} reported {p} of ${n} {unit}, "
            f"a {topic} change versus prior period."
        )
    return " ".join(sentences)


@dataclass(frozen=True)
class Corpus:
    docs: list[Document]
    queries: list[Query]


def generate(spec: DataSpec) -> Corpus:
    rng = np.random.default_rng(spec.seed)
    n_cat = min(spec.n_categories, len(CATEGORIES))
    cats = CATEGORIES[:n_cat]
    docs: list[Document] = []
    topics = list(TOPIC_PHRASES.keys())
    doc_company: list[str] = []
    doc_topic: list[str] = []
    for doc_id in range(spec.n_docs):
        cat = cats[doc_id % n_cat]
        company = COMPANIES[rng.integers(0, len(COMPANIES))]
        year = int(rng.integers(2018, 2026))
        topic = topics[rng.integers(0, len(topics))]
        title = f"{company} {cat} {year} - {topic}"
        text = _make_text(rng, company, topic, year)
        docs.append(
            Document(
                doc_id=doc_id, title=title, text=text, category=cat, company=company, year=year
            )
        )
        doc_company.append(company)
        doc_topic.append(topic)
    # Index docs by (company, topic) so the truth set is sharp
    pair_index: dict[tuple[str, str], list[int]] = {}
    for doc_id, (c, t) in enumerate(zip(doc_company, doc_topic, strict=True)):
        pair_index.setdefault((c, t), []).append(doc_id)
    queries: list[Query] = []
    valid_pairs = [p for p, ids in pair_index.items() if len(ids) >= 1]
    for qi in range(spec.n_queries):
        pair = valid_pairs[rng.integers(0, len(valid_pairs))]
        company, topic = pair
        phrase = TOPIC_PHRASES[topic][rng.integers(0, len(TOPIC_PHRASES[topic]))]
        rel = pair_index[pair]  # all docs about this (company, topic) pair are relevant
        q_text = f"What did {company} report about {phrase}?"
        queries.append(
            Query(
                query_id=qi,
                text=q_text,
                relevant_doc_ids=rel,
                category=cats[rng.integers(0, n_cat)],
                answer_must_mention=[phrase, company.split(" ")[0]],
            )
        )
    return Corpus(docs=docs, queries=queries)
