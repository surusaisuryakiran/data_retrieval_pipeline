"""Hybrid retrieval combining Dense Vector Search and BM25 using Reciprocal Rank Fusion (RRF)."""
from __future__ import annotations

import time
from typing import Any

from config.settings import DEFAULT_DENSE_WEIGHT, DEFAULT_RRF_K
from retrieval.base import PipelineResponse, RetrievalResult
from retrieval.dense_retriever import DenseRetrieverPipeline
from retrieval.sparse_retriever import SparseRetrieverPipeline


class HybridRetrieverPipeline:
    """Fuses Dense and Sparse rankings with weighted Reciprocal Rank Fusion."""

    strategy_key = "hybrid"
    display_name = "Hybrid Retrieval (RRF)"

    def __init__(
        self,
        dense_retriever: DenseRetrieverPipeline,
        sparse_retriever: SparseRetrieverPipeline,
    ) -> None:
        self.dense_retriever = dense_retriever
        self.sparse_retriever = sparse_retriever

    def retrieve(
        self,
        query: str,
        top_k: int = 4,
        dense_weight: float = DEFAULT_DENSE_WEIGHT,
        rrf_k: int = DEFAULT_RRF_K,
    ) -> PipelineResponse:
        if not query or not query.strip():
            return PipelineResponse(
                strategy=self.strategy_key,
                display_name=self.display_name,
                query=query,
                error="Query cannot be empty.",
            )

        dense_w = max(0.0, min(1.0, float(dense_weight)))
        sparse_w = round(1.0 - dense_w, 4)
        start = time.perf_counter()

        try:
            n_chunks = len(self.sparse_retriever.chunks)
            if n_chunks == 0:
                return PipelineResponse(
                    strategy=self.strategy_key,
                    display_name=self.display_name,
                    query=query.strip(),
                    error="No indexed chunks available for hybrid retrieval.",
                )

            candidate_k = min(max(top_k * 3, 12), n_chunks)
            dense_resp = self.dense_retriever.retrieve(query.strip(), top_k=candidate_k)
            sparse_resp = self.sparse_retriever.retrieve(query.strip(), top_k=candidate_k)

            if dense_resp.error and sparse_resp.error:
                return PipelineResponse(
                    strategy=self.strategy_key,
                    display_name=self.display_name,
                    query=query.strip(),
                    error=f"Both retrievers failed: Dense=({dense_resp.error}) | Sparse=({sparse_resp.error})",
                )

            fused_scores: dict[str, float] = {}
            chunk_map: dict[str, RetrievalResult] = {}
            provenance: dict[str, dict[str, Any]] = {}

            for res in dense_resp.results:
                cid = res.chunk_id
                fused_scores[cid] = fused_scores.get(cid, 0.0) + dense_w * (1.0 / (rrf_k + res.rank))
                chunk_map[cid] = res
                provenance.setdefault(cid, {})["dense_rank"] = res.rank
                provenance[cid]["dense_score"] = res.score

            for res in sparse_resp.results:
                cid = res.chunk_id
                # Only count sparse contribution if score > 0 or if dense had nothing
                contribution = sparse_w * (1.0 / (rrf_k + res.rank))
                if res.score <= 0 and dense_resp.results:
                    contribution *= 0.25
                fused_scores[cid] = fused_scores.get(cid, 0.0) + contribution
                if cid not in chunk_map:
                    chunk_map[cid] = res
                provenance.setdefault(cid, {})["sparse_rank"] = res.rank
                provenance[cid]["bm25_score"] = res.score
                provenance[cid]["matched_terms"] = res.extra.get("matched_terms", [])

            ranked_ids = sorted(fused_scores.keys(), key=lambda c: fused_scores[c], reverse=True)
            final_ids = ranked_ids[: min(max(1, top_k), len(ranked_ids))]

            results: list[RetrievalResult] = []
            for rank, cid in enumerate(final_ids, start=1):
                base = chunk_map[cid]
                prov = provenance[cid]
                results.append(
                    RetrievalResult(
                        rank=rank,
                        chunk_id=cid,
                        content=base.content,
                        score=round(float(fused_scores[cid]), 5),
                        score_label="RRF Score",
                        source=base.source,
                        metadata=dict(base.metadata),
                        extra={
                            "dense_weight": dense_w,
                            "sparse_weight": sparse_w,
                            "rrf_k": rrf_k,
                            **prov,
                        },
                    )
                )

            elapsed = (time.perf_counter() - start) * 1000.0
            note = (
                f"RRF fusion (dense={dense_w:.2f}, sparse={sparse_w:.2f}, k={rrf_k}) "
                f"over candidate pools of {len(dense_resp.results)} dense + {len(sparse_resp.results)} BM25 chunks."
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
                error=f"Hybrid retrieval failed: {exc}",
            )
