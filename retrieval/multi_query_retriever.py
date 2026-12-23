"""Multi-Query Retrieval using Gemini LLM query expansion (with optional transparent fallback)."""
from __future__ import annotations

import time
from typing import Any

from config.settings import DEFAULT_RRF_K
from retrieval.base import PipelineResponse, RetrievalResult
from retrieval.dense_retriever import DenseRetrieverPipeline
from utils.gemini_client import generate_alternative_queries, is_gemini_configured
from utils.helpers import tokenize_text

_SYNONYM_MAP = {
    "leave": ["vacation", "time off", "pto", "days off"],
    "vacation": ["annual leave", "holiday", "time off"],
    "remote": ["work from home", "hybrid", "telecommute"],
    "stipend": ["allowance", "reimbursement", "budget"],
    "allowance": ["stipend", "reimbursement", "cap"],
    "desk": ["home-office", "equipment", "monitor"],
    "money": ["stipend", "reimbursement", "cost", "usd"],
    "pay": ["reimbursed", "cost", "usd", "expense"],
    "security": ["incident", "password", "mfa", "encryption"],
    "sick": ["medical", "absence", "health"],
    "flight": ["travel", "business class", "economy"],
    "hotel": ["lodging", "night", "travel cap"],
    "meal": ["food", "per day", "travel expense"],
    "rag": ["retrieval augmented generation", "retrieval", "grounded context"],
    "hybrid": ["bm25", "dense", "reciprocal rank fusion"],
    "bm25": ["sparse", "keyword", "lexical"],
    "mmr": ["maximum marginal relevance", "diversity", "redundancy"],
    "compression": ["filter", "extract", "relevant sentences"],
}


def _heuristic_expand_queries(query: str, num_queries: int = 3) -> list[str]:
    """Generate simple rule-based keyword/synonym query variants when offline."""
    tokens = tokenize_text(query, remove_stopwords=True)
    if not tokens:
        return []

    variants: list[str] = []
    # Variant 1: Focused keyword query
    kw_variant = " ".join(tokens)
    if kw_variant.lower() != query.strip().lower():
        variants.append(kw_variant)

    # Variant 2: Synonym-substituted query
    expanded_terms: list[str] = []
    replaced = False
    for tok in tokens:
        if tok in _SYNONYM_MAP:
            expanded_terms.extend(_SYNONYM_MAP[tok][:2])
            replaced = True
        else:
            expanded_terms.append(tok)
    if replaced:
        variants.append(" ".join(dict.fromkeys(expanded_terms)))

    # Variant 3: Broader key-term phrase
    if len(tokens) >= 2:
        variants.append(" ".join(tokens[-2:] + tokens[:-2]))

    # Deduplicate while preserving order
    unique: list[str] = []
    seen = {query.strip().lower()}
    for v in variants:
        if v.strip() and v.lower() not in seen:
            seen.add(v.lower())
            unique.append(v.strip())
        if len(unique) >= num_queries:
            break
    return unique


class MultiQueryRetrieverPipeline:
    """Expands a query into multiple variants, retrieves via Dense search, deduplicates via RRF."""

    strategy_key = "multi_query"
    display_name = "Multi-Query Retrieval"

    def __init__(self, dense_retriever: DenseRetrieverPipeline) -> None:
        self.dense_retriever = dense_retriever

    def retrieve(
        self,
        query: str,
        top_k: int = 4,
        num_queries: int = 3,
        api_key: str | None = None,
        allow_offline_fallback: bool = True,
        rrf_k: int = DEFAULT_RRF_K,
    ) -> PipelineResponse:
        if not query or not query.strip():
            return PipelineResponse(
                strategy=self.strategy_key,
                display_name=self.display_name,
                query=query,
                error="Query cannot be empty.",
            )
        if not self.dense_retriever.vector_store.is_ready:
            return PipelineResponse(
                strategy=self.strategy_key,
                display_name=self.display_name,
                query=query.strip(),
                error="FAISS vector store is not indexed yet. Upload and index documents first.",
            )

        start = time.perf_counter()
        orig = query.strip()
        generated: list[str] = []
        mode_note = ""

        if is_gemini_configured(api_key):
            try:
                generated = generate_alternative_queries(
                    orig, num_queries=num_queries, api_key=api_key
                )
                mode_note = f"Generated {len(generated)} alternative query variant(s) via Google Gemini."
            except Exception as exc:
                if not allow_offline_fallback:
                    return PipelineResponse(
                        strategy=self.strategy_key,
                        display_name=self.display_name,
                        query=orig,
                        latency_ms=round((time.perf_counter() - start) * 1000.0, 2),
                        error=f"Gemini query generation failed: {exc}",
                    )
                generated = _heuristic_expand_queries(orig, num_queries=num_queries)
                mode_note = (
                    f"Gemini call failed ({exc}). Used offline keyword/synonym expansion fallback "
                    f"({len(generated)} variant(s))."
                )
        else:
            if not allow_offline_fallback:
                return PipelineResponse(
                    strategy=self.strategy_key,
                    display_name=self.display_name,
                    query=orig,
                    latency_ms=round((time.perf_counter() - start) * 1000.0, 2),
                    error="Google Gemini API key not configured. Add GOOGLE_API_KEY or enable offline query expansion fallback.",
                )
            generated = _heuristic_expand_queries(orig, num_queries=num_queries)
            mode_note = (
                "Gemini API key not configured — ran transparent offline keyword/synonym expansion "
                f"({len(generated)} variant(s)). Add GOOGLE_API_KEY for LLM-generated queries."
            )

        all_queries = [orig] + generated
        try:
            n_chunks = len(self.dense_retriever.vector_store.chunks)
            per_query_k = min(max(top_k * 2, 6), n_chunks)

            fused: dict[str, float] = {}
            best_sim: dict[str, float] = {}
            chunk_map: dict[str, RetrievalResult] = {}
            matched_queries: dict[str, list[str]] = {}

            for q_text in all_queries:
                resp = self.dense_retriever.retrieve(q_text, top_k=per_query_k)
                if resp.error:
                    continue
                for res in resp.results:
                    cid = res.chunk_id
                    fused[cid] = fused.get(cid, 0.0) + 1.0 / (rrf_k + res.rank)
                    if cid not in chunk_map or res.score > best_sim.get(cid, -1e9):
                        chunk_map[cid] = res
                        best_sim[cid] = res.score
                    matched_queries.setdefault(cid, [])
                    if q_text not in matched_queries[cid]:
                        matched_queries[cid].append(q_text)

            ranked_ids = sorted(fused.keys(), key=lambda c: fused[c], reverse=True)
            actual_k = min(max(1, top_k), len(ranked_ids))

            results: list[RetrievalResult] = []
            for rank, cid in enumerate(ranked_ids[:actual_k], start=1):
                base = chunk_map[cid]
                hits_from = matched_queries.get(cid, [])
                extra: dict[str, Any] = {
                    "matched_queries": hits_from,
                    "query_hit_count": len(hits_from),
                    "total_queries_run": len(all_queries),
                    "best_cosine_score": round(float(best_sim.get(cid, 0.0)), 4),
                }
                results.append(
                    RetrievalResult(
                        rank=rank,
                        chunk_id=cid,
                        content=base.content,
                        score=round(float(fused[cid]), 5),
                        score_label="Multi-Query RRF",
                        source=base.source,
                        metadata=dict(base.metadata),
                        extra=extra,
                    )
                )

            elapsed = (time.perf_counter() - start) * 1000.0
            return PipelineResponse(
                strategy=self.strategy_key,
                display_name=self.display_name,
                query=orig,
                results=results,
                latency_ms=round(elapsed, 2),
                generated_queries=generated,
                notes=f"{mode_note} Merged {len(chunk_map)} unique candidate chunk(s) across {len(all_queries)} queries.",
            )
        except Exception as exc:
            elapsed = (time.perf_counter() - start) * 1000.0
            return PipelineResponse(
                strategy=self.strategy_key,
                display_name=self.display_name,
                query=orig,
                latency_ms=round(elapsed, 2),
                generated_queries=generated,
                error=f"Multi-query retrieval failed: {exc}",
            )
