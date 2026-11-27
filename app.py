"""ForgeAI dashboard. Run: streamlit run app.py"""
import json, tempfile
from pathlib import Path
import pandas as pd
import streamlit as st
from forgeai import config, intake, llm
from forgeai.ingest import load_documents
from forgeai.pipeline import run_factory
from forgeai.runner import Agent

ART = config.ROOT / "artifacts"
st.set_page_config(page_title="ForgeAI", page_icon="⚒", layout="wide")
st.markdown("""<style>
.stApp{background:#f6f4ef;color:#0b1f33} [data-testid=stSidebar]{background:#0b1f33}
[data-testid=stSidebar] *{color:#e9efe9 !important} h1,h2,h3{color:#0b1f33;letter-spacing:-.5px}
.card{background:#fff;border-left:5px solid #14b8a6;padding:14px 18px;border-radius:6px;margin-bottom:8px}
.fail{border-left-color:#d9534f}.ok{border-left-color:#14b8a6}
.metric{font-size:2.1rem;font-weight:700;color:#0f766e}</style>""", unsafe_allow_html=True)

def load(run, name):
    p = ART / run / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

runs = sorted(p.name for p in ART.iterdir() if (p / "scorecard.json").exists()) if ART.exists() else []
st.sidebar.markdown("## ⚒ ForgeAI\n*the agent that builds agents*")
page = st.sidebar.radio("Navigate", ["Overview", "Create Agent", "Requirements", "Agent Factory", "Evaluation Results", "Optimization History", "Quality Report", "Chat With Generated Agent"])
run = st.sidebar.selectbox("Run", runs) if runs else None
st.sidebar.caption(f"Provider: {config.PROVIDER} (ollama reachable: {llm.ollama_available()})")

def need_run():
    if not run:
        st.info("No runs yet. Use **Create Agent** or run `python -m forgeai.pipeline hr`."); st.stop()

if page == "Overview":
    st.title("ForgeAI")
    st.write("Brief + documents → requirements → groundability check → agent definition → generated evals → judge → critic/optimizer loop → honest report.")
    cols = st.columns(max(len(runs), 1))
    for col, r in zip(cols, runs):
        sc = load(r, "scorecard.json")
        held = sc.get('held_out',{}); held_str = f" | held-out {held.get('score','?')}" if held else ''
        col.markdown(f"<div class='card'><b>{r}</b><div class='metric'>{sc['initial']['score']} → {sc['final']['score']}</div>pass rate {sc['final']['pass_rate']}%{held_str} · mode <code>{sc['mode']}</code></div>", unsafe_allow_html=True)
    st.caption("Deterministic-mode scores validate the pipeline, not LLM quality.")

elif page == "Create Agent":
    st.title("Create Agent")
    name = st.text_input("Agent name (folder id)", "my_agent")
    brief = st.text_area("Brief", "I need an assistant that answers questions for staff covering ...", height=110)
    up = st.file_uploader("Upload documents (.md .txt .pdf .csv)", accept_multiple_files=True)
    folder = st.text_input("...or existing folder path", "")
    docs_dir = None
    if up:
        docs_dir = config.ROOT / "workspace" / name / "docs"; docs_dir.mkdir(parents=True, exist_ok=True)
        for f in up: (docs_dir / f.name).write_bytes(f.getvalue())
    elif folder and Path(folder).is_dir():
        docs_dir = Path(folder)
    if docs_dir and st.button("1. Generate clarification questions"):
        st.session_state["qs"] = intake.make_questions(brief, load_documents(docs_dir))
    answers = {q["key"]: st.text_input(q["question"], key="q_" + q["key"]) for q in st.session_state.get("qs", [])}
    provider = st.selectbox("Model provider", ["deterministic", "ollama"])
    if docs_dir and st.button("2. Run factory", type="primary"):
        bar, msg = st.progress(0), st.empty()
        def prog(m):
            msg.write(m); bar.progress(int(m[0]) / 7)
        _, _, _, _ = run_factory(name, brief, docs_dir, answers, provider, progress=prog)
        st.success("Done. Pick the run in the sidebar."); st.rerun()

elif page == "Requirements":
    need_run(); st.title("Requirements & Groundability")
    st.json(load(run, "requirements.json"))
    for t in load(run, "groundability.json")["topics"]:
        icon = {"supported": "🟢", "partial": "🟡", "unsupported": "🔴"}[t["status"]]
        st.write(f"{icon} **{t['topic']}** — {t['status']} (coverage {t['coverage']}, evidence {t['best_evidence']})")

elif page == "Agent Factory":
    need_run(); st.title("Agent Definition")
    d = load(run, "agent_definition.json")
    c1, c2 = st.columns(2)
    c1.subheader("Tools attached"); c1.write([f"{t['name']} — {t['reason']}" for t in d["tools"]] or "none")
    c1.subheader("Retrieval"); c1.json(d["retrieval"])
    c2.subheader("System prompt"); c2.code(d["system_prompt"])
    st.download_button("Download agent_definition.json", json.dumps(d, indent=2), "agent_definition.json")

elif page == "Evaluation Results":
    need_run(); st.title("Evaluation Results & Failure Inspector")
    it = st.selectbox("Iteration", [int(p.stem[-1]) for p in sorted((ART / run).glob("eval_results_iter*.json"))])
    res = load(run, f"eval_results_iter{it}.json")
    st.dataframe(pd.DataFrame([{"id": r["case"]["id"], "type": r["case"]["type"], "pass": "✅" if r["judgement"]["pass"] else "❌",
                                "score": r["judgement"]["score"], "category": r["judgement"]["category"]} for r in res]), use_container_width=True)
    st.subheader("Failure Inspector")
    fails = [r for r in res if not r["judgement"]["pass"]]
    if not fails: st.success("No failures at this iteration.")
    for r in fails:
        with st.expander(f"{r['case']['id']} [{r['judgement']['category']}] {r['case']['question']}"):
            st.write("**Why:**", r["judgement"]["reason"]); st.write("**Expected facts:**", r["case"]["key_facts"], "from", r["case"]["expected_sources"])
            st.write("**Agent answer:**", r["response"]["answer"])
            st.markdown("**Evidence Trail**")
            for h in r["response"]["retrieved"]:
                st.markdown(f"<div class='card fail'><b>{h['source']}</b> · {h['heading']} · score {h['score']}<br>{h['text']}</div>", unsafe_allow_html=True)

elif page == "Optimization History":
    need_run(); st.title("Agent Evolution Timeline")
    sc = load(run, "scorecard.json")
    df = pd.DataFrame(sc["per_iteration"]).set_index("iteration")
    # Add 'kept' as a column if present
    if "kept" in df.columns:
        st.dataframe(df[["score","pass_rate","kept","failure_categories"]], use_container_width=True)
    held_sc = load(run, "scorecard_held_out.json")
    if held_sc:
        st.info(f"**Held-out score (never seen by optimizer):** {held_sc['score']} | pass rate {held_sc['pass_rate']}% | failures: {held_sc['failure_categories'] or 'none'}")
    st.line_chart(df[["score", "pass_rate"]])
    st.bar_chart(pd.DataFrame({f"iter {r['iteration']}": r["by_type"] for r in sc["per_iteration"]}))
    for h in load(run, "iteration_log.json"):
        st.markdown(f"### Iteration {h['iteration']} — score {h['summary']['score']}" + ("" if h["iteration"] == 0 else f" ({h['score_before']} → {h['score_after']}, {'kept' if h['kept'] else 'reverted'})"))
        st.write("Failures:", h["summary"]["failure_categories"] or "none")
        for c in h["changes"]: st.write(f"- **{c['category']}**: {c['change']} — {c['why']}")

elif page == "Quality Report":
    need_run(); st.title("Quality Report")
    rep = (ART / run / "final_report.md").read_text(encoding="utf-8")
    st.markdown(rep); st.download_button("Download report", rep, "final_report.md")
    for f in sorted((ART / run).glob("*.json")):
        st.download_button(f"⬇ {f.name}", f.read_bytes(), f.name, key=f.name)

elif page == "Chat With Generated Agent":
    need_run(); st.title("Chat")
    @st.cache_resource
    def get_agent(r): return Agent.from_file(ART / r / "agent_definition.json")
    ag = get_agent(run)
    st.caption(f"mode: {ag.provider} · tools: {ag.tools or 'none'}")
    q = st.chat_input("Ask the generated agent")
    if q:
        st.chat_message("user").write(q)
        r = ag.answer(q)
        with st.chat_message("assistant"):
            st.write(r["answer"])
            for c in r["citations"]: st.caption(f"📄 {c['source']} · {c['heading']} · {c['score']}")
            with st.expander("Evidence Trail"):
                for h in r["retrieved"]: st.markdown(f"**{h['source']}** · {h['heading']} · {h['score']}\n\n{h['text']}")
