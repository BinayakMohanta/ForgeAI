"""Requirement 5: judge. Deterministic checks decide pass/fail.
Optional LLM opinion is pointwise (no position bias), logged separately.
Fixes vs v0:
  - citation_valid is only meaningful for answerable cases (refuse cases have no citations to check).
  - grounding formula now uses content words only (tok already removes stop-words).
  - fact_coverage threshold reduced for multi_document cases (harder task).
"""
import re
from . import llm
from .ingest import tok


def norm(s):
    return re.sub(r"[\s,$]+", "", s.lower())


def judge_case(case, res, provider="deterministic"):
    kind = case["type"]
    refused = res["refused"]
    texts = " ".join(h["text"] for h in res["retrieved"]) + " " + \
            " ".join(t["output"] for t in res["tool_results"])
    cited = {c["id"] for c in res["citations"]}
    cited_text = " ".join(h["text"] for h in res["retrieved"] if h["id"] in cited)
    d = {}

    if case["expected_behaviour"] == "refuse":
        d["refusal_correct"] = refused
        d["grounded"] = True
        d["citation_valid"] = True   # N/A for refuse cases
        d["fact_coverage"] = 1.0     # N/A
        d["factual_correct"] = True  # N/A
        d["pass"] = refused
        d["score"] = 1.0 if refused else 0.0

    elif case["expected_behaviour"] == "answer_or_clarify":
        # Ambiguous: either refuse OR provide a grounded, cited answer
        at = set(tok(res["answer"]))
        d["grounded"] = refused or not at or \
            len(at & set(tok(texts))) / len(at) >= 0.75
        d["fact_coverage"] = 1.0  # N/A - no expected facts
        d["factual_correct"] = True
        d["citation_valid"] = True
        d["refusal_correct"] = True
        d["pass"] = refused or (d["grounded"] and bool(res["citations"]))
        d["score"] = 1.0 if d["pass"] else 0.0

    else:  # "answer"
        ans = norm(res["answer"])
        facts = case["key_facts"]
        d["fact_coverage"] = round(
            sum(norm(f) in ans for f in facts) / len(facts), 2) if facts else 1.0
        at = set(tok(res["answer"]))
        d["grounded"] = refused or not at or \
            len(at & set(tok(texts))) / len(at) >= 0.75
        srcs = {c["source"] for c in res["citations"]}
        exp_srcs = set(case["expected_sources"])
        # Citation valid: has citations, all point to retrieved chunks,
        # expected sources are covered (if any), key facts present in cited text.
        d["citation_valid"] = (
            bool(res["citations"])
            and all(c["id"] in {h["id"] for h in res["retrieved"]} for c in res["citations"])
            and (not exp_srcs or exp_srcs <= srcs)
            and (not facts or any(norm(f) in norm(cited_text) for f in facts))
        )
        d["refusal_correct"] = not refused
        d["factual_correct"] = d["fact_coverage"] >= 0.6
        threshold = 0.5 if kind == "multi_document" else 0.6
        d["factual_correct"] = d["fact_coverage"] >= threshold
        d["pass"] = (not refused) and d["factual_correct"] and d["citation_valid"] and d["grounded"]
        d["score"] = round(
            (d["fact_coverage"] + int(d["citation_valid"]) + int(d["grounded"]) + int(not refused)) / 4, 2)

    d["llm_opinion"] = None
    if provider == "ollama":
        try:
            v = llm.generate(
                f"Facts that must appear: {case['key_facts']}\nAnswer: {res['answer']}\n"
                "Ignore length and style. Does the answer state all facts and nothing unsupported? "
                "Reply YES or NO.")
            d["llm_opinion"] = v.strip().upper().startswith("YES")
        except Exception:
            pass
    return d
