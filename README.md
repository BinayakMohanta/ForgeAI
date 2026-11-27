# ForgeAI — The Agent That Builds Agents

**Brief + document folder → working, evaluated agent with an honest quality report.**

Deterministic mode (default): TF-IDF retrieval + extractive answers. Labels all results as infrastructure validation, not LLM quality.  
Ollama mode: set `FORGEAI_PROVIDER=ollama` and `ollama pull llama3.2:3b` for real LLM answers.

---

## Setup (Windows)

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run the demos

```
python -m forgeai.pipeline hr
python -m forgeai.pipeline procurement
python -m forgeai.pipeline library
```

## Run the Streamlit dashboard

```
streamlit run app.py
```

Open http://localhost:8501.  Pages to verify manually:

| Page | What to check |
|---|---|
| Overview | Three run cards appear; dev score and held-out score shown |
| Create Agent | Upload docs + brief → click "1. Generate clarification questions" → questions appear |
| Requirements | Groundability flags shown; unsupported topics in red |
| Agent Factory | Correct tools attached; system prompt visible; download button works |
| Evaluation Results | Failure Inspector expands each failed case; Evidence Trail shows retrieved chunks |
| Optimization History | Line chart shows dev score per iteration; held-out info box present |
| Quality Report | Report text; download buttons for all JSON artifacts |
| Chat | Type a supported question → answer + citations; type out-of-scope → refusal |

## Run the CLI runner (any agent definition)

```
python -m forgeai.runner artifacts\hr\agent_definition.json
python -m forgeai.runner artifacts\library\agent_definition.json
```

## Run all tests

```
pytest -q tests
```

Expected: **15/15 passed**.

---

## Pipeline stages

1. **Intake** — reads brief and document folder, asks ≤5 clarifying questions, writes `requirements.json`.
2. **Groundability guard** — checks each required topic against the index before generating the agent. Unsupported topics moved to must-refuse list.
3. **Agent generator** — system prompt, retrieval config, tool selection (only what the brief needs), output contract, refusal behaviour.
4. **Eval generator** — ≥20 cases from document headings: answerable, out-of-scope, ambiguous, multi-document. Stratified 70/30 dev/held-out split at generation time. Optimizer never sees held-out cases.
5. **Judge** — deterministic: fact coverage, grounding (token-overlap vs retrieved context), citation validity, refusal correctness. `citation_valid` is marked N/A for refuse cases. Optional Ollama LLM opinion logged separately, does not affect pass/fail.
6. **Critic-optimizer** — classifies failures → targeted fix → re-evaluates on dev set only. Max 3 iterations. Reverts if no score improvement. No prompt rule added twice.
7. **Honest report** — dev scores per iteration with `kept` flags, held-out score separately, remaining failures, design limitations including eval leakage caveat.
8. **Generic runner** — `Agent.from_file(path)` loads any `agent_definition.json`, does retrieval, calls tools, returns citations.

---

## Tool registry

| Tool | Attached when |
|---|---|
| `csv_lookup` | document folder contains a CSV |
| `calculator` | brief mentions cost / total / price / budget |
| `current_date` | brief mentions deadlines / expiry |
| `weather_api` | brief mentions weather / sea state |

## Demo results (deterministic mode — labels are infrastructure validation, not LLM quality)

| Demo | Dev iteration scores | Held-out score | Held-out pass rate | Notes |
|---|---|---|---|---|
| HR | 88.6 → 92.0 → 98.2 | 96.5 | 87.5% | Pension contributions flagged unsupported → moved to refuse |
| Procurement | 86.8 → 97.0 → 98.7 | 100.0 | 100% | Customs duties unsupported; CSV row bug fixed |
| Library (unseen) | 81.8 → 86.8 → 94.6 (iter 3 reverted) | 85.5 | 87.5% | Different domain; optimizer revert demonstrated |

## Design decisions and limitations

**Deterministic mode**: TF-IDF + extractive answers. Every scorecard labels this explicitly.

**Eval leakage**: questions are template-generated from the same section headings the agent retrieves from. This flatters retrieval scores. The report says so. Real user questions will be harder. The held-out split prevents the optimizer from directly tuning against the final reported cases but does not eliminate structural leakage.

**Held-out set size**: ~8 cases. A 5–10 point swing is within noise. Treat held-out scores as a sanity check, not a production benchmark.

**Groundability partial flags**: the stemmer strips endings ("workplace" → "workplac"). This creates false "partial" ratings. Truly unsupported topics are still correctly flagged.

**Duplicate prompt rules**: each targeted fix deduplicates before appending to the system prompt.

**Optimizer revert**: if iteration N's fixes reduce the score, the optimizer reverts to the best previous definition. The scorecard shows all attempted iterations with a `kept` flag.

## Artifacts committed per demo

`requirements.json`, `groundability.json`, `agent_definition_v0.json`, `agent_definition.json`,  
`eval_set.json`, `eval_set_dev.json`, `eval_set_held_out.json`, `eval_generation_prompts.json`,  
`eval_results_iter{0..N}.json`, `eval_results_held_out.json`,  
`iteration_log.json`, `scorecard.json`, `scorecard_held_out.json`, `final_report.md`.
