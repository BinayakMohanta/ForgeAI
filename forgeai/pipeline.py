"""End-to-end factory: brief + docs -> tested agent + artifacts (with held-out eval split)."""
import json, sys
from pathlib import Path
from . import config, intake, groundability, generator, evalgen, optimizer, report, tools, llm
from .ingest import load_documents, chunk_documents, Index


def _save(path, obj):
    path.write_text(
        obj if isinstance(obj, str) else json.dumps(obj, indent=2, ensure_ascii=False),
        encoding="utf-8")


def run_factory(name, brief, docs_dir, answers=None, provider=None, out_root=None, progress=print):
    provider = llm.resolve_provider(provider)
    out = Path(out_root or config.ROOT / "artifacts") / name
    out.mkdir(parents=True, exist_ok=True)
    try:
        kdir = str(Path(docs_dir).resolve().relative_to(config.ROOT))
    except ValueError:
        kdir = str(Path(docs_dir).resolve())
    docs = load_documents(docs_dir)

    progress("1/8 intake interview")
    qs = intake.make_questions(brief, docs)
    _save(out / "intake_questions.json", qs)
    req = intake.build_requirements(brief, docs, qs, answers or {})

    progress("2/8 groundability guard")
    ground = groundability.check(req, Index(chunk_documents(docs, config.DEFAULT_RETRIEVAL["chunk_size"])))
    req = groundability.apply_to_requirements(req, ground)
    _save(out / "groundability.json", ground)
    _save(out / "requirements.json", req)

    progress("3/8 agent generation + tool selection")
    defn = generator.generate(name, req, tools.select_tools(brief, docs), kdir)
    _save(out / "agent_definition_v0.json", defn)

    progress("4/8 eval generation (dev + held-out split)")
    dev_cases, held_cases, gen_prompts = evalgen.generate(docs, req, provider)
    all_cases = dev_cases + held_cases
    _save(out / "eval_set.json", all_cases)
    _save(out / "eval_set_dev.json", dev_cases)
    _save(out / "eval_set_held_out.json", held_cases)
    _save(out / "eval_generation_prompts.json", gen_prompts)
    progress(f"   dev={len(dev_cases)} held={len(held_cases)} cases, mode={provider}")

    progress(f"5/8 evaluate + optimise on DEV set ({len(dev_cases)} cases)")
    history, best = optimizer.optimize(defn, dev_cases, provider)

    progress("6/8 score on HELD-OUT set (never seen by optimizer)")
    held_results, held_summary = optimizer.evaluate(best["definition"], held_cases, provider)
    _save(out / "eval_results_held_out.json", held_results)
    _save(out / "scorecard_held_out.json", held_summary)

    for h in history:
        _save(out / f"eval_results_iter{h['iteration']}.json", h["results"])
    _save(out / "agent_definition.json", best["definition"])
    _save(out / "iteration_log.json", [
        {k: v for k, v in h.items() if k not in ("results", "definition")} for h in history])

    progress("7/8 scorecard")
    _save(out / "scorecard.json", {
        "mode": provider,
        "initial": history[0]["summary"], "final": best["summary"],
        "held_out": held_summary,
        "per_iteration": [{"iteration": h["iteration"], "kept": h.get("kept", "baseline"), **h["summary"]} for h in history],
    })

    progress("8/8 report")
    _save(out / "final_report.md",
          report.build_report(name, req, ground, history, best, held_summary, provider))

    return out, history, best, held_summary


if __name__ == "__main__":
    demo = sys.argv[1]
    d = config.ROOT / "demos" / demo
    brief = (d / "brief.txt").read_text(encoding="utf-8").strip()
    answers = json.loads((d / "answers.json").read_text(encoding="utf-8"))
    out, hist, best, held = run_factory(demo, brief, d / "docs", answers)
    print("artifacts ->", out)
    print("dev scores:", [h["summary"]["score"] for h in hist])
    print("held-out:", held["score"])
