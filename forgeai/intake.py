"""Requirement 1: intake interviewer (max 5 questions, structured requirements)."""
import re
from . import config


def extract_topics(brief, docs):
    m = re.search(r"(?:covering|including|about|regarding|on topics such as|topics:)\s+(.+)$", brief.strip().rstrip("."), re.I)
    if m:
        return [t.strip() for t in re.split(r",|\band\b", m.group(1)) if t.strip()]
    return []


def make_questions(brief, docs):
    qs = []
    if not re.search(r"\bfor\s+[\w\s]+?(staff|team|officers?|employees|users|customers|managers|crew)\b", brief, re.I):
        qs.append({"key": "audience", "question": "Who will use this agent (role / audience)?"})
    qs.append({"key": "tone", "question": "What tone should the agent use (e.g. formal, friendly, concise)?"})
    if not extract_topics(brief, docs):
        qs.append({"key": "topics", "question": "Which topics must it be able to answer (comma separated)?"})
    names = ", ".join(d["source"] for d in docs)
    qs.append({"key": "refuse", "question": f"The folder contains: {names}. Which topics must the agent refuse (comma separated)?"})
    qs.append({"key": "citations", "question": "Should every answer cite its source document? (yes/no)"})
    return qs[: config.MAX_QUESTIONS]


DEFAULTS = {"audience": "general staff", "tone": "professional and concise", "refuse": "legal advice, medical advice, topics outside the documents",
            "citations": "yes", "topics": ""}


def build_requirements(brief, docs, questions, answers):
    a = {q["key"]: (answers.get(q["key"]) or DEFAULTS.get(q["key"], "")) for q in questions}
    m = re.search(r"\bfor\s+([\w\s]+?(?:staff|team|officers?|employees|users|customers|managers|crew))\b", brief, re.I)
    topics = extract_topics(brief, docs) or [t.strip() for t in a.get("topics", "").split(",") if t.strip()]
    return {
        "brief": brief,
        "scope": brief.strip(),
        "audience": a.get("audience") or (m.group(1) if m else DEFAULTS["audience"]),
        "tone": a.get("tone", DEFAULTS["tone"]),
        "must_answer_topics": topics,
        "must_refuse_topics": [t.strip() for t in a.get("refuse", DEFAULTS["refuse"]).split(",") if t.strip()],
        "require_citations": str(a.get("citations", "yes")).lower().startswith("y"),
        "documents": [d["source"] for d in docs],
        "clarifications": [{"question": q["question"], "answer": a[q["key"]]} for q in questions],
    }
