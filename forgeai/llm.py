"""Model provider abstraction. 'deterministic' = no LLM (infrastructure validation only)."""
import json, urllib.request
from . import config


def ollama_available(url=None):
    try:
        urllib.request.urlopen((url or config.OLLAMA_URL) + "/api/tags", timeout=1.5)
        return True
    except Exception:
        return False


def resolve_provider(requested=None):
    p = requested or config.PROVIDER
    if p == "ollama" and not ollama_available():
        print("[forgeai] Ollama not reachable -> falling back to deterministic mode")
        return "deterministic"
    return p


def generate(prompt, system="", model=None, timeout=120):
    body = json.dumps({"model": model or config.OLLAMA_MODEL, "prompt": prompt, "system": system,
                       "stream": False, "options": {"temperature": 0.1}}).encode()
    req = urllib.request.Request(config.OLLAMA_URL + "/api/generate", body, {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=timeout).read())["response"].strip()
