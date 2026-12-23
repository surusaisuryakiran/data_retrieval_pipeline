"""Text cleaning and recursive document chunking with rich metadata."""
from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config.settings import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE
from utils.helpers import make_doc_slug


@dataclass
class ProcessingStats:
    """Summary statistics produced after cleaning and chunking."""

    num_documents: int
    total_raw_chars: int
    total_cleaned_chars: int
    num_chunks: int
    avg_chunk_chars: float
    min_chunk_chars: int
    max_chunk_chars: int
    chunk_size: int
    chunk_overlap: int


def clean_text(text: str) -> str:
    """Normalize line breaks, control chars, and redundant whitespace while keeping structure."""
    if not text:
        return ""
    # Normalize CRLF/CR to LF
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    # Remove null bytes and non-printable control chars (keep tab/newline)
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", cleaned)
    # Collapse excessive spaces/tabs within lines
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    # Strip trailing spaces on each line
    cleaned = "\n".join(line.strip() for line in cleaned.split("\n"))
    # Collapse 3+ consecutive newlines to paragraph break
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def process_documents(
    documents: list[Document],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    apply_cleaning: bool = True,
) -> tuple[list[Document], ProcessingStats]:
    """Clean and split documents into overlapping chunks with deterministic chunk IDs."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and strictly less than chunk_size.")

    total_raw_chars = sum(len(d.page_content or "") for d in documents)
    cleaned_docs: list[Document] = []
    for doc in documents:
        content = clean_text(doc.page_content) if apply_cleaning else (doc.page_content or "").strip()
        if not content:
            continue
        cleaned_docs.append(Document(page_content=content, metadata=dict(doc.metadata)))

    total_cleaned_chars = sum(len(d.page_content) for d in cleaned_docs)
    if not cleaned_docs:
        stats = ProcessingStats(
            num_documents=0,
            total_raw_chars=total_raw_chars,
            total_cleaned_chars=0,
            num_chunks=0,
            avg_chunk_chars=0.0,
            min_chunk_chars=0,
            max_chunk_chars=0,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        return [], stats

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ", ""],
        length_function=len,
        is_separator_regex=False,
    )

    raw_chunks = splitter.split_documents(cleaned_docs)

    # Assign stable chunk_id per source document
    doc_counters: dict[str, int] = defaultdict(int)
    doc_totals: dict[str, int] = defaultdict(int)
    for chunk in raw_chunks:
        src = str(chunk.metadata.get("source", "unknown"))
        doc_totals[src] += 1

    final_chunks: list[Document] = []
    unique_sources: set[str] = set()
    chunk_lengths: list[int] = []

    for global_idx, chunk in enumerate(raw_chunks):
        text = chunk.page_content.strip()
        if not text:
            continue
        meta = dict(chunk.metadata)
        source = str(meta.get("source", "unknown"))
        unique_sources.add(source)
        local_idx = doc_counters[source]
        doc_counters[source] += 1
        slug = make_doc_slug(source)
        chunk_id = f"{slug}::c{local_idx:03d}"

        meta.update(
            {
                "chunk_id": chunk_id,
                "chunk_index": local_idx,
                "global_index": global_idx,
                "total_chunks_in_doc": doc_totals[source],
                "char_count": len(text),
                "word_count": len(text.split()),
            }
        )
        final_chunks.append(Document(page_content=text, metadata=meta))
        chunk_lengths.append(len(text))

    avg_len = sum(chunk_lengths) / len(chunk_lengths) if chunk_lengths else 0.0
    stats = ProcessingStats(
        num_documents=len(unique_sources),
        total_raw_chars=total_raw_chars,
        total_cleaned_chars=total_cleaned_chars,
        num_chunks=len(final_chunks),
        avg_chunk_chars=round(avg_len, 1),
        min_chunk_chars=min(chunk_lengths) if chunk_lengths else 0,
        max_chunk_chars=max(chunk_lengths) if chunk_lengths else 0,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return final_chunks, stats
