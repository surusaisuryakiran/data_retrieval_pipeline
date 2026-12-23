"""Sparse keyword-based retrieval using BM25Okapi."""
from __future__ import annotations

import time

from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from retrieval.base import PipelineResponse, RetrievalResult
from utils.helpers import tokenize_text


class SparseRetrieverPipeline:
    """Lexical BM25 retrieval preserving hyphenated codes, acronyms, and exact terms."""

    strategy_key = "sparse"
    display_name = "Sparse Retrieval (BM25)"

    def __init__(self, chunks: list[Document], k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = list(chunks)
        self.k1 = k1
        self.b = b
        self.tokenized_corpus: list[list[str]] = [
            tokenize_text(doc.page_content) for doc in self.chunks
        ]
        # Avoid ZeroDivisionError if corpus has only empty docs
        non_empty = any(len(toks) > 0 for toks in self.tokenized_corpus)
        self.bm25: BM25Okapi | None = (
            BM25Okapi(self.tokenized_corpus, k1=self.k1, b=self.b) if non_empty else None
        )

    def retrieve(self, query: str, top_k: int = 4) -> PipelineResponse:
        if not query or not query.strip():
            return PipelineResponse(
                strategy=self.strategy_key,
                display_name=self.display_name,
                query=query,
                error="Query cannot be empty.",
            )
        if not self.chunks or self.bm25 is None:
            return PipelineResponse(
                strategy=self.strategy_key,
                display_name=self.display_name,
                query=query,
                error="BM25 index is empty. Upload and index documents first.",
            )

        start = time.perf_counter()
        try:
            query_tokens = tokenize_text(query.strip())
            if not query_tokens:
                return PipelineResponse(
                    strategy=self.strategy_key,
                    display_name=self.display_name,
                    query=query.strip(),
                    latency_ms=round((time.perf_counter() - start) * 1000.0, 2),
                    notes="No searchable lexical tokens found in the query.",
                )

            scores = self.bm25.get_scores(query_tokens)
            ranked_indices = sorted(
                range(len(scores)), key=lambda i: float(scores[i]), reverse=True
            )
            actual_k = min(max(1, top_k), len(self.chunks))
            top_indices = ranked_indices[:actual_k]

            q_token_set = set(query_tokens)
            results: list[RetrievalResult] = []
            positive_count = 0
            for rank, idx in enumerate(top_indices, start=1):
                score = float(scores[idx])
                if score > 0:
                    positive_count += 1
                doc = self.chunks[idx]
                meta = dict(doc.metadata)
                doc_token_set = set(self.tokenized_corpus[idx])
                matched_terms = sorted(q_token_set & doc_token_set)
                results.append(
                    RetrievalResult(
                        rank=rank,
                        chunk_id=str(meta.get("chunk_id", f"chunk_{rank}")),
                        content=doc.page_content,
                        score=round(score, 4),
                        score_label="BM25 Score",
                        source=str(meta.get("source", "unknown")),
                        metadata=meta,
                        extra={
                            "matched_terms": matched_terms,
                            "term_match_count": len(matched_terms),
                            "query_term_count": len(q_token_set),
                        },
                    )
                )

            elapsed = (time.perf_counter() - start) * 1000.0
            note = (
                f"BM25Okapi (k1={self.k1}, b={self.b}) matched {positive_count}/{actual_k} top chunk(s) with positive term score."
            )
            return PipelineResponse(
                strategy=self.strategy_key,
                display_name=self.display_name,
                query=query.strip(),
                results=results,
                latency_ms=round(elapsed, 2),
                notes=note,
            )
        except Exception as exc:
            elapsed = (time.perf_counter() - start) * 1000.0
            return PipelineResponse(
                strategy=self.strategy_key,
                display_name=self.display_name,
                query=query.strip(),
                latency_ms=round(elapsed, 2),
                error=f"BM25 retrieval failed: {exc}",
            )
