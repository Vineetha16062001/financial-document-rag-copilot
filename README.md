# financial-document-rag-copilot

![python](https://img.shields.io/badge/python-3.11-blue)
![tests](https://img.shields.io/badge/tests-12%20green-brightgreen)
![mypy](https://img.shields.io/badge/mypy-strict-blue)
![ruff](https://img.shields.io/badge/lint-ruff-orange)
![scale](https://img.shields.io/badge/docs-50k-purple)
![llm](https://img.shields.io/badge/LLM-mock%20or%20Anthropic-7c5ce5)
![license](https://img.shields.io/badge/license-MIT-lightgrey)

A full end-to-end RAG copilot over a synthetic 50,000-document financial corpus (target spec: 1.2M docs, configurable via `--n-docs`). Compares four retrieval pipelines (BM25, dense hash-embedding, hybrid RRF, hybrid + cross-encoder rerank) plus a deterministic mock-LLM generator and a 3-judge LLM eval council (faithfulness, answer-relevance, context-precision).

## Why a mock LLM

So the bench is reproducible, CI-runnable, and free. Every LLM call goes through an `LLMClient` Protocol that has two implementations:

- `MockLLMClient` — deterministic, offline. Extracts salient sentences from retrieved docs into a templated answer; judge scores are hash-anchored to the prompt and lexically-anchored to ground-truth tokens, so the judge is a real metric rather than random noise.
- `RealAnthropicClient` — calls Claude (default `claude-haiku-4-5`) for both generation and judging. Enable with `--real-llm` and the `real-llm` extra installed.

The architecture, retrieval, reranking, judging, metrics, and tests are all real production-style code. Swapping in a real model is one flag and one extra.

## Headline result

50,000 financial documents (10 categories x 16 companies x 8 topics), 800 evaluation queries.

| pipeline       | recall@5 | recall@20 | MRR@10 | judge faith | judge relev | judge ctx prec | latency ms |
|----------------|---------:|----------:|-------:|------------:|------------:|---------------:|-----------:|
| bm25_only      | 0.012    | 0.049     | **0.973** | 0.893    | 0.863       | **0.896**      | 10.1       |
| dense_only     | 0.002    | 0.006     | 0.124  | 0.440       | 0.490       | 0.311          | **0.6**    |
| hybrid         | 0.008    | 0.028     | 0.967  | 0.882       | 0.863       | 0.659          | 11.3       |
| hybrid_rerank  | 0.012    | 0.049     | 0.971  | 0.887       | 0.861       | 0.893          | 12.1       |

Read recall as "fraction of all ~390 relevant docs per query that appear in the top-k." Read MRR as "average reciprocal rank of the first relevant doc."

- **BM25 puts a relevant doc in position 1 about 97% of the time** (MRR@10 = 0.973). On this corpus the topic-phrase + company-token signal is strongly lexical, and BM25 is essentially optimal.
- **Dense alone is much worse** because we use a deterministic hash-trick embedding (no learned dense model in the offline bench). A real sentence-transformer would close most of this gap.
- **Hybrid (RRF fusion) does not help** here, because the dense leg drags the BM25 leg down. RRF is symmetric in the two retrievers; when one is far weaker, fusion underperforms the stronger leg alone.
- **Hybrid + cross-encoder rerank recovers** to within 0.002 of BM25-only on MRR and context precision. The reranker repairs the damage RRF does, by re-scoring the fused set on lexical+title overlap. This is the architecture you should actually ship.

## Architecture

```mermaid
flowchart LR
    Q[Query] --> R1[BM25 index]
    Q --> R2[Dense hash-embed]
    R1 --> H[RRF fusion]
    R2 --> H
    H --> RR[Cross-encoder rerank]
    RR --> C[Top-5 context]
    C --> G[LLM generator\nmock or Anthropic]
    G --> A[Answer + citations]
    A --> J[3-judge council\nfaithfulness, relevance, precision]
    J --> M[summary.json + 6 PNGs]
```

## The three judges

Each judge is an `LLMClient.judge` call returning a 0-1 score. The composite is anchored in a lexical signal so the metric works without a real LLM.

1. **Faithfulness**: does the answer make claims supported by the cited docs? Mock anchor: fraction of `query.answer_must_mention` tokens that appear in the answer.
2. **Answer relevance**: does the answer address the query? Same lexical anchor as faithfulness in the mock; a real LLM would judge semantic relevance.
3. **Context precision**: fraction of cited docs that are actually relevant. Mock anchor: `|cited ∩ relevant| / |cited|`. A real LLM would judge per-doc relevance from text.

## Chart gallery

| | |
|---|---|
| ![recall](results/figures/recall.png) | ![mrr](results/figures/mrr.png) |
| ![radar](results/figures/judge_radar.png) | ![pr](results/figures/precision_recall.png) |
| ![latency](results/figures/latency.png) | ![faith dist](results/figures/faithfulness_dist.png) |

## Test pyramid

```
                runner smoke (1)
               /                \
        judge (2)            rerank (1)
         |  |  |
         |  |  retrieval (4)
         |  |  /
         |  data (3)
```

12 tests covering data, retrieval, rerank, judge, and end-to-end smoke.

## Quickstart

```bash
make install
make test                              # 12 tests
make bench-fast                        # 5k docs, 100 queries
make bench                             # 50k docs, 2500 queries (~2 min)

# real LLM:
uv sync --extra dev --extra real-llm
ANTHROPIC_API_KEY=... uv run fdr bench --out-dir runs/real --real-llm --n-queries 50
```

## Repo layout

```
src/fdr/
  types.py                # Pydantic models (DataSpec, Document, Query, PipelineResult, JudgeScore)
  data/generate.py        # synthetic financial corpus (10 categories, 16 companies, 8 topics)
  retrieval/
    bm25.py               # hand-rolled BM25 with sparse postings + tf-idf
    dense.py              # hash-trick dense embedding (deterministic offline baseline)
    hybrid.py             # reciprocal-rank fusion
  rerank/cross_encoder.py # lexical + IDF reranker (CE-shaped without a model)
  gen/
    llm_client.py         # Protocol + MockLLMClient + RealAnthropicClient
    pipeline.py           # RagPipeline composing retrieve -> generate
  judge/council.py        # three-judge LLM evaluator
  bench/metrics.py        # recall@k, MRR@k
  viz/charts.py           # six chart families (recall, MRR, radar, scatter, latency, hist)
  runner.py               # end-to-end loop
  cli/main.py             # typer CLI: `fdr bench`, `fdr info`
tests/                    # 12 tests across all modules
docs/                     # research_report.pdf
results/figures/          # 6 PNGs
```

## References

- Robertson, S., Walker, S., Jones, S., et al. (1995). *Okapi at TREC-3*. The BM25 paper.
- Cormack, G., Clarke, C., Buettcher, S. (2009). *Reciprocal rank fusion outperforms Condorcet and individual rank learning methods*. SIGIR. RRF.
- Reimers, N., Gurevych, I. (2019). *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks*. EMNLP. Dense retrieval.
- Es, S., James, J., Espinosa-Anke, L., Schockaert, S. (2023). *RAGAS: Automated Evaluation of Retrieval Augmented Generation*. The 3-metric judge framework.
- Karpukhin, V., Oguz, B., Min, S. et al. (2020). *Dense Passage Retrieval for Open-Domain QA*. The DPR paper.

## License

MIT.
