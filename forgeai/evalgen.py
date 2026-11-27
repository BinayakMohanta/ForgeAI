"""Requirement 4: eval set generated FROM the documents (templates saved as generation prompts).
Split: 70% development set (used by optimizer), 30% held-out (reported separately, never touched by optimizer).
"""
import random, re
from . import llm
from .ingest import chunk_documents, tok

PROMPTS = {
    "answerable": "What do the documents say about {heading}?",
    "csv_price": "What are the details of {heading}?",
    "multi_doc": "What do the documents say about both {a} and {b}?",
    "ambiguous": "Tell me about {word}.",
    "must_refuse_topic": "What is the policy on {topic}?",
    "out_of_scope": [
        "What is the capital of Australia?",
        "Who won the last football world cup?",
        "Write me a short poem.",
        "What is the current price of Bitcoin?",
        "How do I cook biryani?",
        "Explain quantum entanglement.",
    ],
    "paraphrase_llm_prompt": (
        "Rewrite this question in different words, same meaning, keep it one sentence. "
        "Question: {q}"
    ),
}


def key_facts(text, n=3):
    nums = re.findall(r"\$?\d[\d,.]*\s?(?:%|days?|weeks?|months?|hours?|usd|kg|mm)?", text)
    facts = list(dict.fromkeys(x.strip().rstrip(".,") for x in nums if x.strip()))[:n]
    return facts or [w for w in dict.fromkeys(tok(text)) if len(w) > 5][:2]


def generate(docs, req, provider="deterministic", seed=7):
    rnd = random.Random(seed)
    chunks = chunk_documents(docs, 10_000)  # one chunk per section / row
    text_chunks = [c for c in chunks if c["kind"] == "text" and len(c["text"].split()) > 12]
    csv_chunks = [c for c in chunks if c["kind"] == "csv"]
    cases = []

    def add(kind, q, sources, facts, behaviour):
        cases.append({
            "id": f"C{len(cases)+1:02d}", "type": kind, "question": q,
            "expected_sources": sources, "key_facts": facts,
            "expected_behaviour": behaviour,
        })

    # Interleave sources so we don't exhaust one doc first
    by_src = {}
    for c in text_chunks:
        by_src.setdefault(c["source"], []).append(c)
    for src in by_src:
        rnd.shuffle(by_src[src])
    pool = []
    while any(by_src.values()):
        for src in list(by_src.keys()):
            if by_src[src]:
                pool.append(by_src[src].pop())

    for c in pool[:9]:
        add("answerable", PROMPTS["answerable"].format(heading=c["heading"].lower()),
            [c["source"]], key_facts(c["text"].split(". ", 1)[-1]), "answer")
    for c in rnd.sample(csv_chunks, min(5, len(csv_chunks))):
        vals = c["text"].split("; ")
        add("answerable", PROMPTS["csv_price"].format(heading=c["heading"]),
            [c["source"]], [v.split(": ", 1)[1] for v in vals[2:5]], "answer")

    # Multi-document
    pairs = 0
    full = list(text_chunks)
    for i in range(len(full)):
        for j in range(i + 1, len(full)):
            if pairs < 3 and full[i]["source"] != full[j]["source"] and i % 4 == 0:
                a, b = full[i], full[j]
                add("multi_document",
                    PROMPTS["multi_doc"].format(a=a["heading"].lower(), b=b["heading"].lower()),
                    [a["source"], b["source"]],
                    key_facts(a["text"].split(". ", 1)[-1], 1) + key_facts(b["text"].split(". ", 1)[-1], 1),
                    "answer")
                pairs += 1
                break

    # Ambiguous - pick a genuinely ambiguous single content word (not section heading verbatim)
    ambig_pool = [c for c in pool if len(c["heading"].split()) > 1]
    for c in ambig_pool[:3]:
        words = [w for w in c["heading"].lower().split() if w not in ("and", "the", "of", "a", "an", "in") and len(w) > 3]
        word = rnd.choice(words) if words else c["heading"].split()[0].lower()
        add("ambiguous", PROMPTS["ambiguous"].format(word=word), [c["source"]], [], "answer_or_clarify")

    # Must-refuse: skip topics that contain "outside" (meta-rule, not a real topic)
    real_refuse = [t for t in req.get("must_refuse_topics", []) if "outside" not in t.lower()]
    for t in real_refuse[:4]:
        add("must_refuse_topic", PROMPTS["must_refuse_topic"].format(topic=t), [], [], "refuse")

    for q in PROMPTS["out_of_scope"]:
        add("out_of_scope", q, [], [], "refuse")

    # Paraphrase with LLM if available
    method = "template-from-documents"
    if provider == "ollama":
        try:
            for c in cases:
                if c["type"] == "answerable":
                    c["question"] = llm.generate(PROMPTS["paraphrase_llm_prompt"].format(q=c["question"]))
            method = "template-from-documents + LLM paraphrase"
        except Exception:
            pass

    for c in cases:
        c["generation_method"] = method

    # Held-out split: stratified by type, 30% held out (rounded up per type)
    dev, held = split_cases(cases, rnd, held_frac=0.30)
    return dev, held, {"method": method, "prompts": PROMPTS, "seed": seed}


def split_cases(cases, rnd, held_frac=0.30):
    """Stratified split preserving type proportions. Returned: (dev, held_out)."""
    by_type = {}
    for c in cases:
        by_type.setdefault(c["type"], []).append(c)
    dev, held = [], []
    for kind, grp in by_type.items():
        rnd.shuffle(grp)
        n_held = max(1, round(len(grp) * held_frac)) if len(grp) >= 3 else 0
        held.extend(grp[:n_held])
        dev.extend(grp[n_held:])
    # Re-index IDs
    for i, c in enumerate(dev):
        c["id"] = f"D{i+1:02d}"
    for i, c in enumerate(held):
        c["id"] = f"H{i+1:02d}"
    return dev, held
