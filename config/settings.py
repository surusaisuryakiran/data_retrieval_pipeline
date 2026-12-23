"""Centralized configuration and directory paths for the retrieval system."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# Resolve project root reliably regardless of working directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = PROJECT_ROOT / ".env"

# Load .env without overriding already-exported shell variables
load_dotenv(dotenv_path=ENV_PATH, override=False)

DATA_DIR = PROJECT_ROOT / "data"
UPLOADS_DIR = DATA_DIR / "uploads"
INDEX_DIR = DATA_DIR / "index"
SAMPLE_DOCS_DIR = DATA_DIR / "sample_docs"
EVAL_STORE_PATH = DATA_DIR / "eval_ground_truth.json"

for _dir in (DATA_DIR, UPLOADS_DIR, INDEX_DIR, SAMPLE_DOCS_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

# Supported upload extensions
SUPPORTED_EXTENSIONS = (".pdf", ".txt", ".docx", ".csv", ".md")

# Chunking defaults
DEFAULT_CHUNK_SIZE = 500
DEFAULT_CHUNK_OVERLAP = 80
MIN_CHUNK_SIZE = 100
MAX_CHUNK_SIZE = 3000

# Retrieval defaults
DEFAULT_TOP_K = 4
DEFAULT_RRF_K = 60
DEFAULT_DENSE_WEIGHT = 0.6
DEFAULT_MMR_LAMBDA = 0.5
DEFAULT_COMPRESSION_THRESHOLD = 0.15

# Model defaults
DEFAULT_LLM_MODEL = os.getenv("LLM_MODEL", "gemini-3.5-flash-lite")
DEFAULT_GEMINI_EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "models/gemini-embedding-001")
DEFAULT_LOCAL_ST_MODEL = os.getenv("LOCAL_EMBEDDING_MODEL", "all-MiniLM-L6-v2")

# Embedding provider identifiers
PROVIDER_GEMINI = "gemini"
PROVIDER_SENTENCE_TRANSFORMERS = "sentence_transformers"
PROVIDER_OFFLINE_TFIDF = "offline_tfidf"

EMBEDDING_OPTIONS = [
    {
        "id": PROVIDER_OFFLINE_TFIDF,
        "label": "Local Offline TF-IDF + SVD (No API Key)",
        "model": "tfidf-svd-256",
        "requires_key": False,
        "description": "Fast, 100% offline scikit-learn dense vectors. Ideal for instant testing without API keys or heavy downloads.",
    },
    {
        "id": PROVIDER_GEMINI,
        "label": f"Google Gemini ({DEFAULT_GEMINI_EMBEDDING_MODEL})",
        "model": DEFAULT_GEMINI_EMBEDDING_MODEL,
        "requires_key": True,
        "description": "High-quality semantic embeddings via Google Gemini API. Requires GOOGLE_API_KEY.",
    },
    {
        "id": PROVIDER_SENTENCE_TRANSFORMERS,
        "label": f"Sentence Transformers ({DEFAULT_LOCAL_ST_MODEL})",
        "model": DEFAULT_LOCAL_ST_MODEL,
        "requires_key": False,
        "description": "Local neural embeddings via HuggingFace sentence-transformers (optional install).",
    },
]


def get_api_key(override_key: str | None = None) -> str | None:
    """Return Gemini API key from explicit override, GOOGLE_API_KEY, or GEMINI_API_KEY."""
    candidates = [
        override_key,
        os.getenv("GOOGLE_API_KEY"),
        os.getenv("GEMINI_API_KEY"),
    ]
    for key in candidates:
        if key and key.strip() and not key.strip().startswith("your-"):
            return key.strip()
    return None


def is_placeholder_key(value: str | None) -> bool:
    """Check if an API key value looks like an unfilled .env.example placeholder."""
    if not value:
        return True
    lower = value.strip().lower()
    return lower in {"", "none"} or lower.startswith("your-") or "api-key-here" in lower
