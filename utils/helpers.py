"""General helper utilities for tokenization, formatting, hashing, and paths."""
from __future__ import annotations

import hashlib
import html
import re
from pathlib import Path
from typing import Iterable


_TOKEN_PATTERN = re.compile(r"[a-zA-Z0-9]+(?:[-_][a-zA-Z0-9]+)*")
_STOPWORDS = frozenset(
    {
        "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
        "in", "on", "at", "to", "for", "of", "with", "by", "from", "as", "into",
        "about", "that", "this", "these", "those", "it", "its", "and", "or",
        "but", "if", "then", "than", "so", "not", "no", "can", "could", "should",
        "would", "will", "shall", "may", "might", "must", "do", "does", "did",
        "have", "has", "had", "what", "which", "who", "whom", "where", "when",
        "why", "how", "many", "much", "my", "your", "our", "their", "we", "you",
        "i", "me", "us", "them",
    }
)


def tokenize_text(text: str, remove_stopwords: bool = False) -> list[str]:
    """Tokenize text while preserving hyphenated IDs/codes like POL-114 or SEC-INC-7."""
    if not text:
        return []
    tokens = [tok.lower() for tok in _TOKEN_PATTERN.findall(text)]
    if remove_stopwords:
        tokens = [tok for tok in tokens if tok not in _STOPWORDS]
    return tokens


def split_sentences(text: str) -> list[str]:
    """Split text into readable sentences while avoiding broken abbreviations or blank lines."""
    if not text:
        return []
    lines = [line.strip() for line in re.split(r"\n+", text) if line.strip()]
    sentences: list[str] = []
    for line in lines:
        # Preserve markdown headings / bullets as cohesive units
        if line.startswith("#") or len(line) < 90:
            sentences.append(line)
            continue
        parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9#\-])", line)
        for part in parts:
            cleaned = part.strip()
            if cleaned:
                sentences.append(cleaned)
    return sentences


def make_doc_slug(filename: str) -> str:
    """Create a short stable slug from a filename."""
    stem = Path(filename).stem.lower()
    stem = re.sub(r"[^a-z0-9]+", "_", stem).strip("_")
    return stem[:32] or "doc"


def compute_bytes_hash(data: bytes) -> str:
    """Return a short SHA-256 hex digest for deduplication/change detection."""
    return hashlib.sha256(data).hexdigest()[:16]


def compute_corpus_fingerprint(file_entries: Iterable[tuple[str, str]]) -> str:
    """Compute deterministic fingerprint from (filename, hash) pairs."""
    sorted_items = sorted(file_entries)
    payload = "|".join(f"{name}:{h}" for name, h in sorted_items).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def format_chars(count: int) -> str:
    """Human-readable character count."""
    if count >= 1_000_000:
        return f"{count / 1_000_000:.2f}M"
    if count >= 1_000:
        return f"{count / 1_000:.1f}K"
    return str(count)


def highlight_terms_html(text: str, query: str) -> str:
    """Safely HTML-escape text and highlight query keywords for UI display."""
    escaped = html.escape(text)
    terms = sorted(set(tokenize_text(query, remove_stopwords=True)), key=len, reverse=True)
    if not terms:
        return escaped.replace("\n", "<br>")
    pattern = re.compile(
        r"\b(" + "|".join(re.escape(term) for term in terms[:15]) + r")\b",
        re.IGNORECASE,
    )
    highlighted = pattern.sub(
        r'<mark style="background:#FEF08A;color:#0F172A;padding:0 2px;border-radius:3px;">\1</mark>',
        escaped,
    )
    return highlighted.replace("\n", "<br>")


def safe_filename(name: str) -> str:
    """Sanitize uploaded filename to prevent path traversal on Windows/POSIX."""
    base = Path(name).name
    cleaned = re.sub(r'[<>:"/\\|?*]+', "_", base).strip()
    return cleaned or "document.txt"
