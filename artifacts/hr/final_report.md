# ForgeAI Quality Report — hr

**Evaluation mode:** `deterministic` — DETERMINISTIC extractive agent; validates the factory infrastructure, NOT LLM quality.

> **Scoring note:** The optimizer tunes against the **development set** only.
> The **held-out set** (30 %, never seen by the optimizer) gives an independent estimate of generalisation.

## Scores

| Iteration | Dev score | Dev pass rate | Passed | Kept | Failure categories |
|---|---|---|---|---|---|
| 0 | 88.6 | 68.8% | 11/16 | baseline | {'prompt_defect': 4, 'hallucination': 1} |
| 1 | 92.0 | 93.8% | 15/16 | True | {'hallucination': 1} |
| 2 | 98.2 | 100.0% | 16/16 | True | none |

**Initial dev score:** 88.6  |  **Final dev score (best kept):** 98.2

### Held-out score (30 % of cases, never optimised against)

| Score | Pass rate | Passed | Failure categories |
|---|---|---|---|
| 96.5 | 87.5% | 7/8 | {'prompt_defect': 1} |

## Groundability flags

- 'medical benefits' is partial by the documents (missing terms: n/a)
- 'workplace conduct' is partial by the documents (missing terms: ['workplace'])
- 'grievance procedures' is partial by the documents (missing terms: ['procedur'])
- 'pension contributions' is unsupported by the documents (missing terms: ['contribution', 'pension'])

## Changes applied

- Iter 1 (hallucination): min_score 0.08 -> 0.128; added prompt rule — raise refusal threshold, tighten grounding rule | dev score 88.6 → 92.0 (kept)
- Iter 1 (prompt_defect): answer_sentences 2 -> 4; added prompt rule — answers omitted key facts | dev score 88.6 → 92.0 (kept)
- Iter 2 (hallucination): min_score 0.128 -> 0.205; added prompt rule — raise refusal threshold, tighten grounding rule | dev score 92.0 → 98.2 (kept)

## Failed tests in final agent (dev set, 0 failures)


## Remaining issues and limitations

- Extractive/deterministic answers cannot paraphrase or reason; multi-document synthesis is weak.
- Eval questions are template-generated from section headings, so lexical overlap flatters retrieval.
- Held-out set is small (≈7 cases). Scores fluctuate; a 5-point swing is within noise.
- Out-of-scope refusal relies on a TF-IDF score threshold; 'sea' in a shipping context can slip through.
- Ambiguous cases pass on refusal OR any grounded cited answer (no clarification dialogue).
- Tools are exercised only when the question text matches hard-coded regex triggers.
- Ollama mode: LLM opinion is logged but does not affect pass/fail; it is a commentary, not a veto.
