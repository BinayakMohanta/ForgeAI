"""Requirement 7: honest quality report."""


def build_report(name, req, ground, history, best, held_summary, mode):
    first, last = history[0]["summary"], best["summary"]
    L = [
        f"# ForgeAI Quality Report — {name}", "",
        f"**Evaluation mode:** `{mode}`" + (
            " — DETERMINISTIC extractive agent; validates the factory infrastructure, NOT LLM quality."
            if mode == "deterministic" else
            " — local LLM answers; deterministic checks decide pass/fail, LLM opinion logged separately."
        ),
        "",
        "> **Scoring note:** The optimizer tunes against the **development set** only.",
        "> The **held-out set** (30 %, never seen by the optimizer) gives an independent estimate of generalisation.",
        "",
        "## Scores",
        "",
        "| Iteration | Dev score | Dev pass rate | Passed | Kept | Failure categories |",
        "|---|---|---|---|---|---|",
    ]
    for h in history:
        s = h["summary"]
        L.append(
            f"| {h['iteration']} | {s['score']} | {s['pass_rate']}% |"
            f" {s['passed']}/{s['total']} | {h.get('kept', 'baseline')} |"
            f" {s['failure_categories'] or 'none'} |"
        )
    L += [
        "",
        f"**Initial dev score:** {first['score']}  |  **Final dev score (best kept):** {last['score']}",
        "",
        "### Held-out score (30 % of cases, never optimised against)",
        "",
        f"| Score | Pass rate | Passed | Failure categories |",
        "|---|---|---|---|",
        f"| {held_summary['score']} | {held_summary['pass_rate']}% |"
        f" {held_summary['passed']}/{held_summary['total']} |"
        f" {held_summary['failure_categories'] or 'none'} |",
        "",
    ]
    if held_summary["score"] >= 100:
        L += [
            "> WARNING: 100% held-out score. The held-out set is small and template-generated from the same documents,",
            "> so it is easier than real user traffic. Treat this as an upper bound, not a production benchmark.",
            "",
        ]
    dev_held_gap = round(last["score"] - held_summary["score"], 1)
    if abs(dev_held_gap) > 5:
        sign = "higher" if dev_held_gap > 0 else "lower"
        L += [
            f"> Dev score is {abs(dev_held_gap)} points {sign} than held-out — some optimisation overfit.",
            "",
        ]
    L += [
        "## Groundability flags", "",
    ] + ([f"- {f}" for f in ground["flags"]] or ["- none"]) + ["", "## Changes applied", ""]
    for h in history[1:]:
        for c in h["changes"]:
            L.append(
                f"- Iter {h['iteration']} ({c['category']}): {c['change']} — {c['why']}"
                f" | dev score {h['score_before']} → {h['score_after']}"
                f" ({'kept' if h['kept'] else 'REVERTED'})"
            )
    fails = [r for r in best["results"] if not r["judgement"]["pass"]]
    L += ["", f"## Failed tests in final agent (dev set, {len(fails)} failures)", ""]
    for r in fails:
        L.append(
            f"- **{r['case']['id']}** [{r['judgement']['category']}]"
            f" _{r['case']['question']}_ — {r['judgement']['reason']}"
        )
    L += [
        "", "## Remaining issues and limitations", "",
        "- Extractive/deterministic answers cannot paraphrase or reason; multi-document synthesis is weak.",
        "- Eval questions are template-generated from section headings, so lexical overlap flatters retrieval.",
        "- Held-out set is small (≈7 cases). Scores fluctuate; a 5-point swing is within noise.",
        "- Out-of-scope refusal relies on a TF-IDF score threshold; 'sea' in a shipping context can slip through.",
        "- Ambiguous cases pass on refusal OR any grounded cited answer (no clarification dialogue).",
        "- Tools are exercised only when the question text matches hard-coded regex triggers.",
        "- Ollama mode: LLM opinion is logged but does not affect pass/fail; it is a commentary, not a veto.",
    ]
    return "\n".join(L) + "\n"
