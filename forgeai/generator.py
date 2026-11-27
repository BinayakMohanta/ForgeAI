"""Requirement 3: declarative agent definition from requirements + documents."""
from . import config, tools

SYSTEM_TEMPLATE = """You are {name}, an assistant for {audience}.
Scope: {scope}
Tone: {tone}.

RULES
1. Answer ONLY from the retrieved context (and tool results). Never use outside knowledge.
2. {cite}
3. If the context does not contain the answer, reply exactly: "{refusal}"
4. Must-answer topics: {answer_topics}.
5. Must-refuse topics (always refuse, even if loosely related text is retrieved): {refuse_topics}.
6. Partially supported topics (answer only what the documents state; say what is missing): {partial}.
"""


def generate(name, req, tool_sel, knowledge_dir):
    from .runner import REFUSAL
    prompt = SYSTEM_TEMPLATE.format(
        name=name, audience=req["audience"], scope=req["scope"], tone=req["tone"], refusal=REFUSAL,
        cite="Cite the source document and section for every claim." if req["require_citations"] else "Citations optional.",
        answer_topics=", ".join(req["must_answer_topics"]) or "any topic in the documents",
        refuse_topics=", ".join(req["must_refuse_topics"]) or "none",
        partial=", ".join(req.get("partially_supported_topics", [])) or "none")
    return {
        "name": name, "version": 0, "knowledge_dir": knowledge_dir,
        "system_prompt": prompt,
        "retrieval": dict(config.DEFAULT_RETRIEVAL),
        "tools": [{"name": t["name"], "reason": t["reason"], "description": tools.REGISTRY[t["name"]]} for t in tool_sel],
        "output_contract": {"format": "json", "fields": {"answer": "string", "citations": "list of {source, id, heading}", "refused": "boolean"},
                            "citations_required": req["require_citations"]},
        "refusal_behaviour": {"message": REFUSAL, "triggers": ["best retrieval score below min_score", "topic in must_refuse_topics"]},
        "prompt_rules_added": [],
    }
