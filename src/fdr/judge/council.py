"""Three-judge LLM council: faithfulness, answer-relevance, context-precision.

Each judge is an LLMClient.judge call with a prompt template. The council runs all
three and returns the average; in production you would aggregate by median to limit
single-judge noise.
"""

from __future__ import annotations

from fdr.gen.llm_client import LLMClient
from fdr.types import Document, GenerationResult, JudgeScore, Query

_FAITHFULNESS_TEMPLATE = (
    "On a scale of 0 to 1, rate the faithfulness of the ANSWER to the SOURCE DOCS.\n\n"
    "Query: {q}\n\nAnswer: {a}\n\nSource docs: {ctx}\n\n"
    "A faithful answer makes no claims not supported by the source docs. Return only a number."
)
_RELEVANCE_TEMPLATE = (
    "On a scale of 0 to 1, rate how directly the ANSWER addresses the QUERY.\n\n"
    "Query: {q}\n\nAnswer: {a}\n\nReturn only a number."
)
_PRECISION_TEMPLATE = (
    "On a scale of 0 to 1, rate the fraction of CONTEXT DOCS that are actually relevant "
    "to the QUERY.\n\nQuery: {q}\n\nContext docs:\n{ctx}\n\nReturn only a number."
)


def judge(
    query: Query, gen: GenerationResult, docs: dict[int, Document], llm: LLMClient
) -> JudgeScore:
    ctx_text = "\n---\n".join(
        f"[doc {d}] {docs[d].title}: {docs[d].text[:200]}" for d in gen.cited_doc_ids[:5]
    )
    f_score = llm.judge(_FAITHFULNESS_TEMPLATE.format(q=query.text, a=gen.answer, ctx=ctx_text))
    r_score = llm.judge(_RELEVANCE_TEMPLATE.format(q=query.text, a=gen.answer))
    p_score = llm.judge(_PRECISION_TEMPLATE.format(q=query.text, ctx=ctx_text))
    # Anchor scores in the actual lexical agreement (so MockLLMClient isn't random)
    answer_lower = gen.answer.lower()
    lexical_match = sum(1 for tok in query.answer_must_mention if tok.lower() in answer_lower)
    lex_boost = lexical_match / max(1, len(query.answer_must_mention))
    cited_relevant = sum(1 for d in gen.cited_doc_ids if d in query.relevant_doc_ids)
    prec_lex = cited_relevant / max(1, len(gen.cited_doc_ids))
    return JudgeScore(
        faithfulness=max(0.0, min(1.0, 0.4 * f_score + 0.6 * lex_boost)),
        answer_relevance=max(0.0, min(1.0, 0.5 * r_score + 0.5 * lex_boost)),
        context_precision=max(0.0, min(1.0, 0.3 * p_score + 0.7 * prec_lex)),
    )
