"""Maximum Marginal Relevance (MMR) retrieval balancing relevance and diversity."""
from __future__ import annotations

import time

import numpy as np

from config.settings import DEFAULT_MMR_LAMBDA
from modules.vector_store import VectorStoreManager
from retrieval.base import PipelineResponse, RetrievalResult


class MMRRetrieverPipeline:
    """Iterative MMR selection over FAISS candidate embeddings using exact cosine similarity."""

    strategy_key = "mmr"
    display_name = "MMR Retrieval"

    def __init__(self, vector_store: VectorStoreManager) -> None:
        self.vector_store = vector_store

    def retrieve(
        self,
        query: str,
        top_k: int = 4,
        lambda_mult: float = DEFAULT_MMR_LAMBDA,
        fetch_k: int | None = None,
    ) -> PipelineResponse:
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

        lam = max(0.0, min(1.0, float(lambda_mult)))
        start = time.perf_counter()

        try:
            n_total = len(self.vector_store.chunks)
            actual_k = min(max(1, top_k), n_total)
            pool_size = fetch_k if fetch_k is not None else max(actual_k * 4, 20)
            pool_size = min(max(actual_k, pool_size), n_total)

            q_vec, pool = self.vector_store.get_candidate_pool_with_indices(
                query.strip(), fetch_k=pool_size
            )
            if not pool:
                return PipelineResponse(
                    strategy=self.strategy_key,
                    display_name=self.display_name,
                    query=query.strip(),
                    latency_ms=round((time.perf_counter() - start) * 1000.0, 2),
                    notes="No candidate chunks retrieved.",
                )

            positions = [p[0] for p in pool]
            docs = [p[1] for p in pool]
            cand_vecs = self.vector_store.get_vectors_for_indices(positions)
            query_sims = np.dot(cand_vecs, q_vec)

            selected_local: list[int] = []
            selected_meta: list[tuple[int, float, float, float]] = []  # (idx, mmr_score, q_sim, max_div_sim)
            remaining = list(range(len(docs)))

            for step in range(actual_k):
                if not remaining:
                    break
                if step == 0:
                    best_idx = max(remaining, key=lambda i: float(query_sims[i]))
                    q_sim = float(query_sims[best_idx])
                    selected_local.append(best_idx)
                    selected_meta.append((best_idx, q_sim, q_sim, 0.0))
                    remaining.remove(best_idx)
                else:
                    sel_vecs = cand_vecs[selected_local]
                    best_idx = -1
                    best_mmr = -1e9
                    best_q_sim = 0.0
                    best_red = 0.0
                    for idx in remaining:
                        q_sim = float(query_sims[idx])
                        redundancy = float(np.max(np.dot(sel_vecs, cand_vecs[idx])))
                        mmr_val = lam * q_sim - (1.0 - lam) * redundancy
                        if mmr_val > best_mmr:
                            best_mmr = mmr_val
                            best_idx = idx
                            best_q_sim = q_sim
                            best_red = redundancy
                    selected_local.append(best_idx)
                    selected_meta.append((best_idx, best_mmr, best_q_sim, best_red))
                    remaining.remove(best_idx)

            results: list[RetrievalResult] = []
            for rank, (local_idx, mmr_score, q_sim, max_red) in enumerate(selected_meta, start=1):
                doc = docs[local_idx]
                meta = dict(doc.metadata)
                results.append(
                    RetrievalResult(
                        rank=rank,
                        chunk_id=str(meta.get("chunk_id", f"chunk_{rank}")),
                        content=doc.page_content,
                        score=round(float(q_sim), 4),
                        score_label="Relevance (Cosine)",
                        source=str(meta.get("source", "unknown")),
                        metadata=meta,
                        extra={
                            "lambda": lam,
                            "mmr_score": round(float(mmr_score), 4),
                            "max_redundancy": round(float(max_red), 4),
                            "fetch_k": pool_size,
                        },
                    )
                )

            elapsed = (time.perf_counter() - start) * 1000.0
            note = (
                f"MMR (lambda={lam:.2f}, fetch_k={pool_size}) selected {len(results)} diverse chunk(s)."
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
                error=f"MMR retrieval failed: {exc}",
            )
