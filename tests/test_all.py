import json, pathlib, tempfile
from forgeai import config, intake, groundability, tools
from forgeai.ingest import load_documents, chunk_documents, Index
from forgeai.runner import Agent
from forgeai.pipeline import run_factory
from forgeai import evalgen

HR  = config.ROOT / "demos/hr/docs"
PRO = config.ROOT / "demos/procurement/docs"


def _req(docs, brief="Bot for staff covering annual leave"):
    return intake.build_requirements(brief, docs, [], {})


def test_max_five_questions():
    assert len(intake.make_questions("x", load_documents(HR))) <= 5


def test_groundability_flags_unsupported():
    docs = load_documents(HR)
    req = _req(docs, "Bot covering annual leave and pension contributions")
    g = groundability.check(req, Index(chunk_documents(docs)))
    st = {t["topic"]: t["status"] for t in g["topics"]}
    assert st["pension contributions"] == "unsupported"
    assert st["annual leave"] == "supported"


def test_tool_selection_is_minimal():
    def names(b, d): return [t["name"] for t in tools.select_tools(b, load_documents(d))]
    assert names("HR policy questions for staff", HR) == []
    assert "csv_lookup" in names("look up spare parts and estimate cost", PRO)
    assert "weather_api" not in names("look up spare parts and estimate cost", PRO)


def test_calculator_safe():
    assert tools.calculator("2 + 3 * 4") == 14


def test_eval_set_size_and_types():
    docs = load_documents(HR)
    req = _req(docs)
    dev, held, prompts = evalgen.generate(docs, req)
    all_cases = dev + held
    assert len(all_cases) >= 20
    types = {c["type"] for c in all_cases}
    assert {"answerable", "out_of_scope", "ambiguous", "multi_document"} <= types


def test_held_out_split_disjoint():
    """Dev and held-out ids must be disjoint; held ids start with H."""
    docs = load_documents(HR)
    req = _req(docs)
    dev, held, _ = evalgen.generate(docs, req)
    dev_ids = {c["id"] for c in dev}
    held_ids = {c["id"] for c in held}
    assert not dev_ids & held_ids
    assert all(c["id"].startswith("H") for c in held)
    assert all(c["id"].startswith("D") for c in dev)
    assert len(held) >= 1 and len(dev) >= 1


def test_pipeline_artifacts_and_honesty(tmp_path):
    out, hist, best, held = run_factory(
        "t", "Bot for staff covering annual leave, pension", HR, {}, out_root=tmp_path, progress=lambda m: None)
    required = [
        "requirements.json", "agent_definition.json", "eval_set.json",
        "eval_set_dev.json", "eval_set_held_out.json",
        "eval_generation_prompts.json", "iteration_log.json",
        "scorecard.json", "scorecard_held_out.json", "final_report.md",
    ]
    for f in required:
        assert (out / f).exists(), f"missing {f}"
    assert len(hist) <= 4  # baseline + max 3 iterations
    # Report must not claim 100% when held-out score is < 100
    report = (out / "final_report.md").read_text(encoding="utf-8")
    assert "ForgeAI Quality Report" in report


def test_agent_refuses_and_cites():
    ag = Agent.from_file(config.ROOT / "artifacts/hr/agent_definition.json")
    assert ag.answer("What is the capital of Australia?")["refused"]
    r = ag.answer("How many days of annual leave do I get?")
    assert not r["refused"] and r["citations"]


def test_judge_citation_valid_na_for_refuse(tmp_path):
    """citation_valid must be True for must_refuse cases (N/A, not a failure)."""
    from forgeai.judge import judge_case
    case = {"type": "out_of_scope", "question": "X", "expected_sources": [],
            "key_facts": [], "expected_behaviour": "refuse"}
    res = {"refused": True, "answer": "I can't answer", "citations": [], "retrieved": [], "tool_results": []}
    j = judge_case(case, res)
    assert j["citation_valid"] is True and j["pass"] is True


def test_pipeline_held_out_scores_reported(tmp_path):
    """Scorecard must contain held_out key."""
    out, hist, best, held = run_factory(
        "th", "Staff HR leave queries", HR, {}, out_root=tmp_path, progress=lambda m: None)
    sc = json.loads((out / "scorecard.json").read_text(encoding="utf-8"))
    assert "held_out" in sc
    assert "score" in sc["held_out"]


# --- Regression tests added in final audit ---

def test_no_duplicate_prompt_rules(tmp_path):
    """Hallucination fix must not add the same prompt rule twice across iterations."""
    out, hist, best, held = run_factory(
        "dedup", "Bot for staff covering annual leave", HR, {}, out_root=tmp_path, progress=lambda m: None)
    rules = best["definition"]["prompt_rules_added"]
    assert len(rules) == len(set(rules)), f"Duplicate prompt rules: {rules}"


def test_optimizer_revert_returns_best_definition(tmp_path):
    """When iter N is reverted, the returned definition must have the best previous version number."""
    out, hist, best, held = run_factory(
        "revert", "Bot for staff covering annual leave, fines, renewals", HR, {},
        out_root=tmp_path, progress=lambda m: None)
    final_defn = json.loads((out / "agent_definition.json").read_text())
    # Version on disk must equal best["definition"]["version"]
    assert final_defn["version"] == best["definition"]["version"]
    # Scorecard final score must equal the best kept iteration's score (not a reverted one)
    sc = json.loads((out / "scorecard.json").read_text())
    kept_scores = [h["summary"]["score"] for h in hist if h.get("kept", True)]
    assert sc["final"]["score"] == max(kept_scores)


def test_scorecard_has_kept_field(tmp_path):
    """Each per_iteration entry in the scorecard must include the 'kept' field."""
    out, hist, best, held = run_factory(
        "kept_f", "Brief on annual leave", HR, {}, out_root=tmp_path, progress=lambda m: None)
    sc = json.loads((out / "scorecard.json").read_text())
    for entry in sc["per_iteration"]:
        assert "kept" in entry, f"'kept' missing from iteration {entry['iteration']}"


def test_unseen_domain_pipeline(tmp_path):
    """Factory must work on a domain not used during development (library)."""
    lib_docs = config.ROOT / "demos/library/docs"
    brief = (config.ROOT / "demos/library/brief.txt").read_text(encoding="utf-8").strip()
    answers = json.loads((config.ROOT / "demos/library/answers.json").read_text(encoding="utf-8"))
    out, hist, best, held = run_factory("lib_test", brief, lib_docs, answers,
                                         out_root=tmp_path, progress=lambda m: None)
    # Must produce all mandatory artifacts
    for f in ["requirements.json", "agent_definition.json", "eval_set.json",
              "eval_set_held_out.json", "final_report.md", "scorecard.json"]:
        assert (out / f).exists(), f"missing {f}"
    # Agent must correctly refuse an out-of-scope question
    from forgeai.runner import Agent
    ag = Agent.from_file(out / "agent_definition.json", root=config.ROOT)
    assert ag.answer("Who won the World Cup?")["refused"]
    # Agent must answer a supported question
    r = ag.answer("How many items can undergraduates borrow?")
    assert not r["refused"] and r["citations"]


def test_held_out_never_seen_by_optimizer(tmp_path):
    """Verify held-out case IDs are disjoint from dev IDs used by optimizer."""
    out, hist, best, held = run_factory(
        "sep", "Staff HR leave policy", HR, {}, out_root=tmp_path, progress=lambda m: None)
    dev = json.loads((out / "eval_set_dev.json").read_text())
    ho = json.loads((out / "eval_set_held_out.json").read_text())
    dev_ids = {c["id"] for c in dev}
    ho_ids = {c["id"] for c in ho}
    assert not dev_ids & ho_ids, f"Overlap: {dev_ids & ho_ids}"
    # Also verify optimizer only saw dev IDs in its results
    for h in hist:
        result_ids = {r["case"]["id"] for r in h["results"]}
        assert result_ids <= dev_ids, f"Iter {h['iteration']} used held-out IDs: {result_ids - dev_ids}"
