"""Dense vector similarity retrieval backed by FAISS."""
from __future__ import annotations

import time

from modules.vector_store import VectorStoreManager
from retrieval.base import PipelineResponse, RetrievalResult


class DenseRetrieverPipeline:
    """Semantic nearest-neighbor retrieval using L2-normalized embeddings in FAISS."""

    strategy_key = "dense"
    display_name = "Dense Vector Retrieval"

    def __init__(self, vector_store: VectorStoreManager) -> None:
        self.vector_store = vector_store

    def retrieve(self, query: str, top_k: int = 4) -> PipelineResponse:
        if not query or not query.strip():
            return PipelineResponse(
                strategy=self.strategy_key,
                display_name=self.display_name,
                query=query,
                error="Query cannot be empty.",
            )
        if not self.vector_store.is_ready:
            return PipelineResponse(
                strategy=self.strategy_key,
                display_name=self.display_name,
                query=query,
                error="FAISS vector store is not indexed yet. Upload and index documents first.",
            )

        start = time.perf_counter()
        try:
            hits = self.vector_store.similarity_search_with_scores(query.strip(), k=top_k)
            results: list[RetrievalResult] = []
            for rank, (doc, score) in enumerate(hits, start=1):
                meta = dict(doc.metadata)
                chunk_id = str(meta.get("chunk_id", f"chunk_{rank}"))
                source = str(meta.get("source", "unknown"))
                results.append(
                    RetrievalResult(
                        rank=rank,
                        chunk_id=chunk_id,
                        content=doc.page_content,
                        score=round(float(score), 4),
                        score_label="Cosine Similarity",
                        source=source,
                        metadata=meta,
                        extra={"embedding_model": self.vector_store.manifest.embedding_model if self.vector_store.manifest else ""},
                    )
                )
            elapsed = (time.perf_counter() - start) * 1000.0
            return PipelineResponse(
                strategy=self.strategy_key,
                display_name=self.display_name,
                query=query.strip(),
                results=results,
                latency_ms=round(elapsed, 2),
                notes=f"Exact cosine search over {len(self.vector_store.chunks)} indexed chunks.",
            )
        except Exception as exc:
            elapsed = (time.perf_counter() - start) * 1000.0
            return PipelineResponse(
                strategy=self.strategy_key,
                display_name=self.display_name,
                query=query.strip(),
                latency_ms=round(elapsed, 2),
                error=f"Dense retrieval failed: {exc}",
            )
