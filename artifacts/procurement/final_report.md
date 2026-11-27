# ForgeAI Quality Report — procurement

**Evaluation mode:** `deterministic` — DETERMINISTIC extractive agent; validates the factory infrastructure, NOT LLM quality.

> **Scoring note:** The optimizer tunes against the **development set** only.
> The **held-out set** (30 %, never seen by the optimizer) gives an independent estimate of generalisation.

## Scores

| Iteration | Dev score | Dev pass rate | Passed | Kept | Failure categories |
|---|---|---|---|---|---|
| 0 | 86.8 | 68.4% | 13/19 | baseline | {'prompt_defect': 5, 'hallucination': 1} |
| 1 | 97.0 | 89.5% | 17/19 | True | {'prompt_defect': 2} |
| 2 | 98.7 | 94.7% | 18/19 | True | {'prompt_defect': 1} |
| 3 | 98.7 | 94.7% | 18/19 | False | {'prompt_defect': 1} |

**Initial dev score:** 86.8  |  **Final dev score (best kept):** 98.7

### Held-out score (30 % of cases, never optimised against)

| Score | Pass rate | Passed | Failure categories |
|---|---|---|---|
| 100.0 | 100.0% | 8/8 | none |

> WARNING: 100% held-out score. The held-out set is small and template-generated from the same documents,
> so it is easier than real user traffic. Treat this as an upper bound, not a production benchmark.

## Groundability flags

- 'part prices' is partial by the documents (missing terms: ['pric'])
- 'lead times' is partial by the documents (missing terms: ['tim'])
- 'supplier payment terms' is partial by the documents (missing terms: n/a)
- 'customs duties' is unsupported by the documents (missing terms: ['custom', 'duti'])

## Changes applied

- Iter 1 (hallucination): min_score 0.08 -> 0.128; added prompt rule — raise refusal threshold, tighten grounding rule | dev score 86.8 → 97.0 (kept)
- Iter 1 (prompt_defect): answer_sentences 2 -> 4; added prompt rule — answers omitted key facts | dev score 86.8 → 97.0 (kept)
- Iter 2 (prompt_defect): answer_sentences 4 -> 6; added prompt rule — answers omitted key facts | dev score 97.0 → 98.7 (kept)
- Iter 3 (prompt_defect): answer_sentences 6 -> 6; added prompt rule — answers omitted key facts | dev score 98.7 → 98.7 (REVERTED)

## Failed tests in final agent (dev set, 1 failures)

- **D06** [prompt_defect] _What do the documents say about delivery and shipping?_ — evidence was retrieved but the answer omitted key facts or cited incompletely

## Remaining issues and limitations

- Extractive/deterministic answers cannot paraphrase or reason; multi-document synthesis is weak.
- Eval questions are template-generated from section headings, so lexical overlap flatters retrieval.
- Held-out set is small (≈7 cases). Scores fluctuate; a 5-point swing is within noise.
- Out-of-scope refusal relies on a TF-IDF score threshold; 'sea' in a shipping context can slip through.
- Ambiguous cases pass on refusal OR any grounded cited answer (no clarification dialogue).
- Tools are exercised only when the question text matches hard-coded regex triggers.
- Ollama mode: LLM opinion is logged but does not affect pass/fail; it is a commentary, not a veto.
