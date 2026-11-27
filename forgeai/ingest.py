"""Document loading, chunking, TF-IDF retrieval (dependency-free; swap in embeddings if desired)."""
import csv, math, re
from collections import Counter
from pathlib import Path

STOP = set("a an the of to in on for and or is are was were be by with at as it this that what which who how do does can i my me we our you your from about say tell policy documents document please should would there their".split())


def tok(s):
    out = []
    for w in re.findall(r"[a-z0-9]+", s.lower()):
        if w in STOP:
            continue
        for suf in ("ing", "ed", "es", "s"):
            if len(w) > 4 and w.endswith(suf):
                w = w[: -len(suf)]
                break
        out.append(w)
    return out


def load_documents(folder):
    docs = []
    for p in sorted(Path(folder).iterdir()):
        ext = p.suffix.lower()
        if ext in (".md", ".txt"):
            docs.append({"source": p.name, "kind": "text", "text": p.read_text(encoding="utf-8")})
        elif ext == ".csv":
            with open(p, newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            docs.append({"source": p.name, "kind": "csv", "rows": rows, "text": ""})
        elif ext == ".pdf":
            from pypdf import PdfReader
            text = "\n\n".join((pg.extract_text() or "") for pg in PdfReader(str(p)).pages)
            docs.append({"source": p.name, "kind": "text", "text": text})
    return docs


def _windows(text, size):
    words = text.split()
    return [" ".join(words[i:i + size]) for i in range(0, max(len(words), 1), size)]


def chunk_documents(docs, chunk_size=120):
    chunks = []
    for d in docs:
        stem, n = Path(d["source"]).stem, 0
        if d["kind"] == "csv":
            for i, row in enumerate(d["rows"]):
                vals = list(row.values())
                text = "; ".join(f"{k}: {v}" for k, v in row.items())
                chunks.append({"id": f"{stem}#r{i+1}", "source": d["source"], "heading": str(vals[1] if len(vals) > 1 else vals[0]),
                               "text": text, "kind": "csv"})
            continue
        sections, head, buf = [], Path(d["source"]).stem.replace("_", " ").title(), []
        for line in d["text"].splitlines():
            if line.startswith("## "):
                if buf:
                    sections.append((head, " ".join(buf)))
                head, buf = line[3:].strip(), []
            elif line.startswith("# "):
                continue
            elif line.strip():
                buf.append(line.strip().lstrip("-* ").strip())
        if buf:
            sections.append((head, " ".join(buf)))
        for head, body in sections:
            for w in _windows(body, chunk_size):
                n += 1
                chunks.append({"id": f"{stem}#{n}", "source": d["source"], "heading": head, "text": f"{head}. {w}", "kind": "text"})
    return chunks


class Index:
    def __init__(self, chunks):
        self.chunks = chunks
        self.by_id = {c["id"]: c for c in chunks}
        self.tf = [Counter(tok(c["text"])) for c in chunks]
        df = Counter(t for tf in self.tf for t in tf)
        n = len(chunks)
        self.idf = {t: math.log((n + 1) / (v + 1)) + 1 for t, v in df.items()}
        self.vecs = [{t: c * self.idf[t] for t, c in tf.items()} for tf in self.tf]
        self.norms = [math.sqrt(sum(v * v for v in vec.values())) or 1 for vec in self.vecs]
        self.vocab = set(df)

    def search(self, query, k=3, kind=None):
        q = Counter(tok(query))
        qv = {t: c * self.idf[t] for t, c in q.items() if t in self.idf}
        qn = math.sqrt(sum(v * v for v in qv.values())) or 1
        scored = []
        for i, vec in enumerate(self.vecs):
            if kind and self.chunks[i]["kind"] != kind:
                continue
            s = sum(w * vec.get(t, 0) for t, w in qv.items()) / (qn * self.norms[i])
            if s > 0:
                scored.append((s, i))
        scored.sort(reverse=True)
        return [(self.chunks[i], round(s, 4)) for s, i in scored[:k]]
