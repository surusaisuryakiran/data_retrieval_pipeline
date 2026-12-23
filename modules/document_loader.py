"""Multi-format document loader supporting PDF, TXT, DOCX, CSV, and Markdown."""
from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
from langchain_core.documents import Document

from config.settings import SUPPORTED_EXTENSIONS
from utils.helpers import compute_bytes_hash, safe_filename


@dataclass
class LoadResult:
    """Result of loading a single file."""

    filename: str
    file_type: str
    file_hash: str
    file_size_bytes: int
    documents: list[Document] = field(default_factory=list)
    total_chars: int = 0
    page_count: int = 0
    warning: str | None = None
    error: str | None = None

    @property
    def success(self) -> bool:
        return self.error is None and len(self.documents) > 0 and self.total_chars > 0


def _decode_bytes(raw: bytes) -> str:
    """Decode text bytes trying UTF-8 variants before Latin-1 fallback."""
    for encoding in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _load_pdf(raw: bytes, filename: str) -> tuple[list[Document], int, str | None]:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(raw))
    if reader.is_encrypted:
        try:
            reader.decrypt("")
        except Exception as exc:
            raise ValueError(f"PDF '{filename}' is password-protected and cannot be read.") from exc

    docs: list[Document] = []
    empty_pages = 0
    for idx, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if not text:
            empty_pages += 1
            continue
        docs.append(
            Document(
                page_content=text,
                metadata={
                    "source": filename,
                    "file_type": "pdf",
                    "page": idx,
                    "total_pages": len(reader.pages),
                },
            )
        )
    warning = None
    if not docs:
        warning = "No selectable text found (this PDF may be scanned/image-only)."
    elif empty_pages > 0:
        warning = f"Skipped {empty_pages} empty/image-only page(s)."
    return docs, len(reader.pages), warning


def _load_docx(raw: bytes, filename: str) -> tuple[list[Document], int, str | None]:
    from docx import Document as DocxDocument

    doc = DocxDocument(io.BytesIO(raw))
    parts: list[str] = []

    for para in doc.paragraphs:
        text = para.text.strip()
        if text:
            parts.append(text)

    for table in doc.tables:
        for row in table.rows:
            cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
            if any(cells):
                parts.append(" | ".join(cells))

    full_text = "\n\n".join(parts).strip()
    if not full_text:
        return [], 1, "DOCX file contains no extractable text."
    return (
        [
            Document(
                page_content=full_text,
                metadata={
                    "source": filename,
                    "file_type": "docx",
                    "page": 1,
                    "total_pages": 1,
                },
            )
        ],
        1,
        None,
    )


def _load_csv(raw: bytes, filename: str) -> tuple[list[Document], int, str | None]:
    text = _decode_bytes(raw)
    if not text.strip():
        return [], 0, "CSV file is empty."
    df = pd.read_csv(io.StringIO(text))
    if df.empty or len(df.columns) == 0:
        return [], 0, "CSV file has no data rows."

    lines: list[str] = []
    cols = [str(c).strip() for c in df.columns]
    for row_idx, row in df.fillna("").iterrows():
        pairs = [f"{col}: {str(val).strip()}" for col, val in zip(cols, row.tolist()) if str(val).strip()]
        if pairs:
            lines.append(f"Row {row_idx + 1} | " + " | ".join(pairs))

    full_text = "\n".join(lines).strip()
    if not full_text:
        return [], 0, "CSV rows contain no non-empty values."

    return (
        [
            Document(
                page_content=full_text,
                metadata={
                    "source": filename,
                    "file_type": "csv",
                    "rows": len(df),
                    "columns": ", ".join(cols),
                    "page": 1,
                },
            )
        ],
        1,
        None,
    )


def _load_text_or_md(raw: bytes, filename: str, ext: str) -> tuple[list[Document], int, str | None]:
    text = _decode_bytes(raw).strip()
    if not text:
        return [], 1, "File is empty."
    return (
        [
            Document(
                page_content=text,
                metadata={
                    "source": filename,
                    "file_type": ext.lstrip("."),
                    "page": 1,
                },
            )
        ],
        1,
        None,
    )


def load_document_from_bytes(filename: str, raw: bytes) -> LoadResult:
    """Extract LangChain Documents from raw uploaded bytes with robust error handling."""
    clean_name = safe_filename(filename)
    ext = Path(clean_name).suffix.lower()
    file_hash = compute_bytes_hash(raw)

    if ext not in SUPPORTED_EXTENSIONS:
        return LoadResult(
            filename=clean_name,
            file_type=ext.lstrip(".") or "unknown",
            file_hash=file_hash,
            file_size_bytes=len(raw),
            error=f"Unsupported file format '{ext}'. Supported: {', '.join(SUPPORTED_EXTENSIONS)}",
        )

    if not raw or len(raw) == 0:
        return LoadResult(
            filename=clean_name,
            file_type=ext.lstrip("."),
            file_hash=file_hash,
            file_size_bytes=0,
            error="Uploaded file is empty (0 bytes).",
        )

    try:
        if ext == ".pdf":
            docs, pages, warning = _load_pdf(raw, clean_name)
        elif ext == ".docx":
            docs, pages, warning = _load_docx(raw, clean_name)
        elif ext == ".csv":
            docs, pages, warning = _load_csv(raw, clean_name)
        else:
            docs, pages, warning = _load_text_or_md(raw, clean_name, ext)

        total_chars = sum(len(d.page_content) for d in docs)
        return LoadResult(
            filename=clean_name,
            file_type=ext.lstrip("."),
            file_hash=file_hash,
            file_size_bytes=len(raw),
            documents=docs,
            total_chars=total_chars,
            page_count=pages,
            warning=warning,
        )
    except Exception as exc:
        return LoadResult(
            filename=clean_name,
            file_type=ext.lstrip("."),
            file_hash=file_hash,
            file_size_bytes=len(raw),
            error=f"Failed to parse '{clean_name}': {exc}",
        )


def load_document_from_path(path: Path) -> LoadResult:
    """Load a document directly from disk."""
    raw = path.read_bytes()
    return load_document_from_bytes(path.name, raw)


def save_uploaded_file(filename: str, raw: bytes, target_dir: Path) -> Path:
    """Persist uploaded bytes safely inside the uploads directory."""
    target_dir.mkdir(parents=True, exist_ok=True)
    out_path = target_dir / safe_filename(filename)
    out_path.write_bytes(raw)
    return out_path


def load_many_documents(items: list[tuple[str, bytes]]) -> list[LoadResult]:
    """Batch-load multiple (filename, bytes) tuples."""
    return [load_document_from_bytes(name, data) for name, data in items]
