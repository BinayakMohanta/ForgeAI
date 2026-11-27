"""Generic agent runner: loads ANY agent_definition.json and answers with retrieval + citations."""
import json, re, sys
from pathlib import Path
from . import config, llm, tools
from .ingest import load_documents, chunk_documents, Index, tok

REFUSAL = "I can't answer that from the provided documents. Please contact the relevant team or rephrase your question."


class Agent:
    def __init__(self, defn, root=None, provider=None):
        self.defn = defn
        self.root = Path(root or config.ROOT)
        self.provider = llm.resolve_provider(provider)
        self.cfg = defn["retrieval"]
        self.docs = load_documents(self.root / defn["knowledge_dir"])
        self.index = Index(chunk_documents(self.docs, self.cfg["chunk_size"]))
        self.tools = [t["name"] for t in defn["tools"]]

    @classmethod
    def from_file(cls, path, root=None, provider=None):
        return cls(json.loads(Path(path).read_text(encoding="utf-8")), root, provider)

    def _retrieve(self, q):
        hits = self.index.search(q, self.cfg["top_k"])
        if "csv_lookup" in self.tools:
            seen = {c["id"] for c, _ in hits}
            hits += [(c, s) for c, s in self.index.search(q, 2, kind="csv") if c["id"] not in seen]
        return hits

    def answer(self, q):
        hits = self._retrieve(q)
        res = {"question": q, "mode": self.provider, "tool_results": [], "retrieved": [
            {"id": c["id"], "source": c["source"], "heading": c["heading"], "score": s, "text": c["text"], "kind": c.get("kind","text")} for c, s in hits]}
        best = hits[0][1] if hits else 0
        if "calculator" in self.tools:
            m = re.search(r"\d[\d.]*(?:\s*[-+*/x×]\s*\(?\d[\d.]*\)?)+", q)
            if m:
                try:
                    res["tool_results"].append({"tool": "calculator", "input": m.group(0), "output": str(tools.calculator(m.group(0)))})
                except Exception:
                    pass
        if "current_date" in self.tools and re.search(r"\b(today|current date)\b", q, re.I):
            res["tool_results"].append({"tool": "current_date", "input": "", "output": tools.current_date()})
        if "weather_api" in self.tools:
            m = re.search(r"weather (?:in|at|for) ([A-Za-z ]+)", q, re.I)
            if m:
                try:
                    res["tool_results"].append({"tool": "weather_api", "input": m.group(1).strip(), "output": tools.weather(m.group(1).strip())})
                except Exception as e:
                    res["tool_results"].append({"tool": "weather_api", "input": m.group(1), "output": f"error: {e}"})
        if (best < self.cfg["min_score"] or not hits) and not res["tool_results"]:
            res.update(answer=REFUSAL, refused=True, citations=[])
            return res
        if self.provider == "ollama":
            ctx = "\n".join(f"[{h['id']}] {h['text']}" for h in res["retrieved"])
            out = llm.generate(f"Context:\n{ctx}\n\nTool results: {res['tool_results']}\n\nQuestion: {q}\nCite chunk ids in square brackets.",
                               system=self.defn["system_prompt"])
            cited = [h for h in res["retrieved"] if h["id"] in out]
            refused = "can't answer" in out.lower() or "cannot answer" in out.lower()
            res.update(answer=out, refused=refused, citations=[] if refused else [{k: h[k] for k in ("id", "source", "heading", "score")} for h in cited])
            return res
        qt = set(tok(q))
        sents = []
        for h in res["retrieved"]:
            if h.get("kind") == "csv":
                # Emit the full CSV row as one unit so prices/fields are not dropped
                sents.append((0.9 * h["score"] + len(qt & set(tok(h["text"]))) * 0.1, h["id"], h["text"]))
            else:
                for s in re.split(r"(?<=[.!?])\s+|;\s+", h["text"]):
                    if len(s.split()) >= 3:
                        sents.append((len(qt & set(tok(s))) + 0.5 * h["score"], h["id"], s.strip()))
        top = sorted(sents, key=lambda x: -x[0])[: self.cfg["answer_sentences"]]
        order = {h["id"]: i for i, h in enumerate(res["retrieved"])}
        top.sort(key=lambda x: order[x[1]])
        ids = list(dict.fromkeys(t[1] for t in top))
        ans = " ".join(t[2] for t in top)
        for t in res["tool_results"]:
            ans += f" [{t['tool']}: {t['output']}]"
        by = {h["id"]: h for h in res["retrieved"]}
        res.update(answer=ans, refused=False, citations=[{k: by[i][k] for k in ("id", "source", "heading", "score")} for i in ids])
        return res


def main():
    ag = Agent.from_file(sys.argv[1])
    print(f"{ag.defn['name']} ready (mode={ag.provider}). Ctrl+C to quit.")
    while True:
        q = input("\nYou: ")
        r = ag.answer(q)
        print("Agent:", r["answer"])
        for c in r["citations"]:
            print("  source:", c["source"], "|", c["heading"], f"({c['score']})")


if __name__ == "__main__":
    main()
