# ForgeAI Quality Report — library

**Evaluation mode:** `deterministic` — DETERMINISTIC extractive agent; validates the factory infrastructure, NOT LLM quality.

> **Scoring note:** The optimizer tunes against the **development set** only.
> The **held-out set** (30 %, never seen by the optimizer) gives an independent estimate of generalisation.

## Scores

| Iteration | Dev score | Dev pass rate | Passed | Kept | Failure categories |
|---|---|---|---|---|---|
| 0 | 81.8 | 75.0% | 12/16 | baseline | {'prompt_defect': 2, 'hallucination': 2} |
| 1 | 86.8 | 87.5% | 14/16 | True | {'hallucination': 2} |
| 2 | 94.6 | 93.8% | 15/16 | True | {'wrong_refusal': 1} |
| 3 | 86.8 | 87.5% | 14/16 | False | {'hallucination': 2} |

**Initial dev score:** 81.8  |  **Final dev score (best kept):** 94.6

### Held-out score (30 % of cases, never optimised against)

| Score | Pass rate | Passed | Failure categories |
|---|---|---|---|
| 85.5 | 87.5% | 7/8 | {'hallucination': 1} |

> Dev score is 9.1 points higher than held-out — some optimisation overfit.

## Groundability flags

- 'the campus library: borrowing rules' is partial by the documents (missing terms: n/a)

## Changes applied

- Iter 1 (hallucination): min_score 0.08 -> 0.128; added prompt rule — raise refusal threshold, tighten grounding rule | dev score 81.8 → 86.8 (kept)
- Iter 1 (prompt_defect): answer_sentences 2 -> 4; added prompt rule — answers omitted key facts | dev score 81.8 → 86.8 (kept)
- Iter 2 (hallucination): min_score 0.128 -> 0.205; added prompt rule — raise refusal threshold, tighten grounding rule | dev score 86.8 → 94.6 (kept)
- Iter 3 (wrong_refusal): min_score 0.205 -> 0.123 — lower refusal threshold so supported questions are answered | dev score 94.6 → 86.8 (REVERTED)

## Failed tests in final agent (dev set, 1 failures)

- **D06** [wrong_refusal] _What do the documents say about renewals?_ — refused although the documents support an answer

## Remaining issues and limitations

- Extractive/deterministic answers cannot paraphrase or reason; multi-document synthesis is weak.
- Eval questions are template-generated from section headings, so lexical overlap flatters retrieval.
- Held-out set is small (≈7 cases). Scores fluctuate; a 5-point swing is within noise.
- Out-of-scope refusal relies on a TF-IDF score threshold; 'sea' in a shipping context can slip through.
- Ambiguous cases pass on refusal OR any grounded cited answer (no clarification dialogue).
- Tools are exercised only when the question text matches hard-coded regex triggers.
- Ollama mode: LLM opinion is logged but does not affect pass/fail; it is a commentary, not a veto.
