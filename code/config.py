"""
config.py — Central configuration for the HackerRank Orchestrate triage agent.

Every tunable parameter is read from environment variables first, then falls
back to a sensible default. A .env file in the repo root is loaded
automatically when python-dotenv is installed.

Override any value before running:
    OLLAMA_MODEL=llama3.1:8b python code/main.py
    MIN_BM25_SCORE=1.0 python code/main.py --sample
"""

import os
import pathlib

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # python-dotenv not installed; env vars must be set manually

# ---------------------------------------------------------------------------
# Repository paths — all other modules resolve paths from here
# ---------------------------------------------------------------------------
REPO_ROOT  = pathlib.Path(__file__).parent.parent
DATA_DIR   = REPO_ROOT / "data"
SAMPLE_CSV = REPO_ROOT / "support_tickets" / "sample_support_tickets.csv"
FULL_CSV   = REPO_ROOT / "support_tickets" / "support_tickets.csv"
OUTPUT_CSV = REPO_ROOT / "support_tickets" / "output.csv"
ERROR_LOG  = REPO_ROOT / "support_tickets" / "error.log"

# ---------------------------------------------------------------------------
# Ollama / LLM
# ---------------------------------------------------------------------------
OLLAMA_BASE_URL: str = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL:    str = os.environ.get("OLLAMA_MODEL",    "llama3.2:3b")

# ---------------------------------------------------------------------------
# Corpus ingestion
# ---------------------------------------------------------------------------
CHUNK_SIZE:    int = int(os.environ.get("CHUNK_SIZE",    "400"))
CHUNK_OVERLAP: int = int(os.environ.get("CHUNK_OVERLAP", "80"))

# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------
TOP_K:           int   = int(os.environ.get("TOP_K",            "5"))
MAX_CHUNK_WORDS: int   = int(os.environ.get("MAX_CHUNK_WORDS",  "150"))
MIN_BM25_SCORE:  float = float(os.environ.get("MIN_BM25_SCORE", "0.5"))

# ---------------------------------------------------------------------------
# LLM generation
# ---------------------------------------------------------------------------
MAX_RETRIES: int = int(os.environ.get("MAX_RETRIES", "2"))
GENERATE_OPTIONS: dict = {
    "temperature": 0,    # deterministic output
    "seed":        42,   # reproducible across runs
    "num_predict": int(os.environ.get("NUM_PREDICT", "512")),
    "num_ctx":     int(os.environ.get("NUM_CTX",     "4096")),
}

# ---------------------------------------------------------------------------
# Output schema
# ---------------------------------------------------------------------------
VALID_STATUSES      = frozenset({"replied", "escalated"})
VALID_REQUEST_TYPES = frozenset({"product_issue", "feature_request", "bug", "invalid"})
