"""Requirement 2: groundability guard. Flags topics the documents cannot support BEFORE generation."""
from .ingest import tok


def check(req, index):
    report = []
    for topic in req["must_answer_topics"]:
        tt = set(tok(topic))
        best_cov, best_chunk = 0.0, None
        for c, tf in zip(index.chunks, index.tf):
            cov = len(tt & set(tf)) / max(len(tt), 1)
            if cov > best_cov:
                best_cov, best_chunk = cov, c
        status = "supported" if best_cov >= 1.0 else "partial" if best_cov >= 0.5 else "unsupported"
        missing = sorted(t for t in tt if t not in index.vocab)
        report.append({"topic": topic, "status": status, "coverage": round(best_cov, 2),
                       "best_evidence": best_chunk["id"] if best_chunk and best_cov > 0 else None,
                       "missing_terms": missing})
    return {"topics": report,
            "flags": [f"'{r['topic']}' is {r['status']} by the documents (missing terms: {r['missing_terms'] or 'n/a'})"
                      for r in report if r["status"] != "supported"],
            "can_generate": any(r["status"] != "unsupported" for r in report) or not report}


def apply_to_requirements(req, ground):
    unsupported = [r["topic"] for r in ground["topics"] if r["status"] == "unsupported"]
    partial = [r["topic"] for r in ground["topics"] if r["status"] == "partial"]
    req["must_answer_topics"] = [t for t in req["must_answer_topics"] if t not in unsupported]
    req["must_refuse_topics"] = req["must_refuse_topics"] + unsupported
    req["partially_supported_topics"] = partial
    req["groundability_flags"] = ground["flags"]
    return req
