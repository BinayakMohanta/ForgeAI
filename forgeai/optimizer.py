"""Requirement 6: failure classification + targeted fixes + max-3-iteration loop."""
import copy
from collections import Counter
from . import config
from .judge import judge_case, norm
from .runner import Agent


def evaluate(defn, cases, provider="deterministic", root=None):
    ag = Agent(defn, root, provider)
    results = []
    for c in cases:
        r = ag.answer(c["question"])
        j = judge_case(c, r, ag.provider)
        j["category"], j["reason"] = (None, "") if j["pass"] else classify(c, r, j)
        results.append({"case": c, "response": r, "judgement": j})
    n = len(results)
    by_type = {}
    for x in results:
        by_type.setdefault(x["case"]["type"], []).append(x["judgement"]["score"])
    summary = {"score": round(100 * sum(x["judgement"]["score"] for x in results) / n, 1),
               "pass_rate": round(100 * sum(x["judgement"]["pass"] for x in results) / n, 1),
               "passed": sum(x["judgement"]["pass"] for x in results), "total": n,
               "by_type": {k: round(100 * sum(v) / len(v), 1) for k, v in by_type.items()},
               "failure_categories": dict(Counter(x["judgement"]["category"] for x in results if x["judgement"]["category"])),
               "mode": ag.provider}
    return results, summary


def classify(case, res, j):
    if case["expected_behaviour"] == "refuse":
        return "hallucination", "answered a question that should have been refused"
    if res["refused"]:
        return "wrong_refusal", "refused although the documents support an answer"
    all_ret = norm(" ".join(h["text"] for h in res["retrieved"]))
    got_src = {h["source"] for h in res["retrieved"]}
    missing_src = set(case["expected_sources"]) - got_src
    if missing_src or (case["key_facts"] and not any(norm(f) in all_ret for f in case["key_facts"])):
        return "retrieval_miss", f"expected source(s)/facts not retrieved (missing sources: {sorted(missing_src) or 'none'})"
    if not j.get("grounded", True):
        return "hallucination", "answer contains content not found in retrieved context"
    return "prompt_defect", "evidence was retrieved but the answer omitted key facts or cited incompletely"


def apply_fixes(defn, summary):
    """Targeted config/prompt patches per failure category. Returns (new_definition, change_log)."""
    d, cats, changes = copy.deepcopy(defn), summary["failure_categories"], []
    r = d["retrieval"]
    wr, hal = cats.get("wrong_refusal", 0), cats.get("hallucination", 0)
    if wr and wr >= hal:
        old = r["min_score"]; r["min_score"] = round(max(0.01, old * 0.6), 3)
        changes.append({"category": "wrong_refusal", "change": f"min_score {old} -> {r['min_score']}", "why": "lower refusal threshold so supported questions are answered"})
    elif hal:
        old = r["min_score"]; r["min_score"] = round(min(0.5, old * 1.6), 3)
        rule = "Refuse any question whose subject is not explicitly stated in the retrieved context."
        if rule not in d["prompt_rules_added"]:
            d["system_prompt"] += f"\n7. {rule}\n"; d["prompt_rules_added"].append(rule)
        changes.append({"category": "hallucination", "change": f"min_score {old} -> {r['min_score']}; added prompt rule", "why": "raise refusal threshold, tighten grounding rule"})
    if cats.get("retrieval_miss"):
        old = (r["top_k"], r["chunk_size"]); r["top_k"] = min(8, r["top_k"] + 2); r["chunk_size"] = max(60, r["chunk_size"] - 30)
        changes.append({"category": "retrieval_miss", "change": f"top_k/chunk_size {old} -> {(r['top_k'], r['chunk_size'])}", "why": "retrieve more, finer-grained evidence"})
    if cats.get("prompt_defect"):
        old = r["answer_sentences"]; r["answer_sentences"] = min(6, old + 2)
        rule = "Include every number, duration, amount and named condition from the context verbatim."
        if rule not in d["prompt_rules_added"]:
            d["system_prompt"] += f"\n8. {rule}\n"; d["prompt_rules_added"].append(rule)
        changes.append({"category": "prompt_defect", "change": f"answer_sentences {old} -> {r['answer_sentences']}; added prompt rule", "why": "answers omitted key facts"})
    d["version"] += 1
    return d, changes


def optimize(defn, cases, provider="deterministic", root=None):
    results, summary = evaluate(defn, cases, provider, root)
    history = [{"iteration": 0, "summary": summary, "definition": defn, "results": results, "changes": []}]
    best = history[0]
    for it in range(1, config.MAX_ITERATIONS + 1):
        if not summary["failure_categories"]:
            break
        new_def, changes = apply_fixes(best["definition"], best["summary"])
        n_results, n_summary = evaluate(new_def, cases, provider, root)
        entry = {"iteration": it, "summary": n_summary, "definition": new_def, "results": n_results, "changes": changes,
                 "score_before": best["summary"]["score"], "score_after": n_summary["score"],
                 "addressed_failures": [x["case"]["id"] for x in best["results"] if x["judgement"]["category"]]}
        changed = (new_def["retrieval"], new_def["system_prompt"]) != (best["definition"]["retrieval"], best["definition"]["system_prompt"])
        entry["kept"] = changed and n_summary["score"] > best["summary"]["score"]
        history.append(entry)
        if entry["kept"] and n_summary["score"] > best["summary"]["score"]:
            best = entry
        elif entry["kept"]:
            best = entry
        else:
            break  # iteration stopped paying for itself: revert to previous best
        summary = best["summary"]
    return history, best
