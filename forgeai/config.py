import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROVIDER = os.environ.get("FORGEAI_PROVIDER", "deterministic")  # "deterministic" | "ollama"
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("FORGEAI_MODEL", "llama3.2:3b")
MAX_QUESTIONS = 5
MAX_ITERATIONS = 3
DEFAULT_RETRIEVAL = {"chunk_size": 120, "top_k": 2, "min_score": 0.08, "answer_sentences": 2}
