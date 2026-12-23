"""Shared data structures returned by every retrieval pipeline."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class RetrievalResult:
    """Standardized retrieved chunk representation across all strategies."""

    rank: int
    chunk_id: str
    content: str
    score: float
    score_label: str
    source: str
    metadata: dict[str, Any] = field(default_factory=dict)
    original_content: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def is_compressed(self) -> bool:
        return self.original_content is not None and self.original_content != self.content


@dataclass
class PipelineResponse:
    """Complete output of executing a single retrieval strategy on a query."""

    strategy: str
    display_name: str
    query: str
    results: list[RetrievalResult] = field(default_factory=list)
    latency_ms: float = 0.0
    generated_queries: list[str] = field(default_factory=list)
    notes: str = ""
    compressed_ratio: float | None = None
    error: str | None = None

    @property
    def unique_sources(self) -> list[str]:
        return sorted({r.source for r in self.results})

    @property
    def chunk_ids(self) -> list[str]:
        return [r.chunk_id for r in self.results]
