"""Standard Information Retrieval metrics (Precision@K, Recall@K, MRR, NDCG@K, Hit@K).

All metrics are computed strictly from real user-provided ground-truth relevance labels.
No fake or placeholder evaluation scores are ever generated.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import pandas as pd

from config.settings import EVAL_STORE_PATH
from retrieval.base import PipelineResponse


@dataclass
class GroundTruthItem:
    """Single user-labeled evaluation query and its relevant items."""

    query_id: str
    query: str
    relevant_chunk_ids: list[str] = field(default_factory=list)
    relevant_sources: list[str] = field(default_factory=list)
    level: str = "chunk"  # "chunk" or "document"

    @property
    def target_set(self) -> set[str]:
        if self.level == "document":
            return {s.strip() for s in self.relevant_sources if s.strip()}
        return {c.strip() for c in self.relevant_chunk_ids if c.strip()}

    @property
    def is_valid(self) -> bool:
        return bool(self.query.strip()) and len(self.target_set) > 0


@dataclass
class QueryEvalResult:
    """Per-query metric breakdown for one pipeline."""

    query_id: str
    query: str
    strategy: str
    k: int
    precision_at_k: float
    recall_at_k: float
    reciprocal_rank: float
    ndcg_at_k: float
    hit_at_k: float
    latency_ms: float
    relevant_found: int
    total_relevant: int
    error: str | None = None


def precision_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    if k <= 0:
        return 0.0
    top_k = retrieved[:k]
    if not top_k:
        return 0.0
    hits = sum(1 for item in top_k if item in relevant)
    return hits / k


def recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    top_k = set(retrieved[:k])
    hits = len(top_k & relevant)
    return hits / len(relevant)


def reciprocal_rank(retrieved: list[str], relevant: set[str], k: int | None = None) -> float:
    candidates = retrieved[:k] if k is not None else retrieved
    for rank, item in enumerate(candidates, start=1):
        if item in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    if k <= 0 or not relevant:
        return 0.0
    top_k = retrieved[:k]
    seen: set[str] = set()
    dcg = 0.0
    for idx, item in enumerate(top_k, start=1):
        # Count each unique relevant item once for fair document-level & chunk-level NDCG
        if item in relevant and item not in seen:
            dcg += 1.0 / math.log2(idx + 1)
            seen.add(item)

    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(idx + 1) for idx in range(1, ideal_hits + 1))
    if idcg == 0.0:
        return 0.0
    return dcg / idcg


def evaluate_response(
    response: PipelineResponse,
    ground_truth: GroundTruthItem,
    k: int,
) -> QueryEvalResult:
    """Evaluate a single PipelineResponse against a GroundTruthItem."""
    relevant = ground_truth.target_set
    if response.error:
        return QueryEvalResult(
            query_id=ground_truth.query_id,
            query=ground_truth.query,
            strategy=response.display_name,
            k=k,
            precision_at_k=0.0,
            recall_at_k=0.0,
            reciprocal_rank=0.0,
            ndcg_at_k=0.0,
            hit_at_k=0.0,
            latency_ms=response.latency_ms,
            relevant_found=0,
            total_relevant=len(relevant),
            error=response.error,
        )

    if ground_truth.level == "document":
        # Deduplicate document sources in rank order for fair doc-level metrics
        retrieved_ids: list[str] = []
        seen_docs: set[str] = set()
        for r in response.results:
            if r.source not in seen_docs:
                retrieved_ids.append(r.source)
                seen_docs.add(r.source)
    else:
        retrieved_ids = [r.chunk_id for r in response.results]

    p_k = precision_at_k(retrieved_ids, relevant, k)
    r_k = recall_at_k(retrieved_ids, relevant, k)
    rr = reciprocal_rank(retrieved_ids, relevant, k=k)
    ndcg = ndcg_at_k(retrieved_ids, relevant, k)
    found = len(set(retrieved_ids[:k]) & relevant)
    hit = 1.0 if found > 0 else 0.0

    return QueryEvalResult(
        query_id=ground_truth.query_id,
        query=ground_truth.query,
        strategy=response.display_name,
        k=k,
        precision_at_k=round(p_k, 4),
        recall_at_k=round(r_k, 4),
        reciprocal_rank=round(rr, 4),
        ndcg_at_k=round(ndcg, 4),
        hit_at_k=hit,
        latency_ms=round(response.latency_ms, 2),
        relevant_found=found,
        total_relevant=len(relevant),
    )


def run_benchmark_suite(
    ground_truth_items: list[GroundTruthItem],
    strategy_keys: list[str],
    runner: Callable[[str, str, int], PipelineResponse],
    k: int = 4,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run all valid ground-truth queries across selected strategies.

    Returns (summary_df, details_df).
    """
    valid_items = [gt for gt in ground_truth_items if gt.is_valid]
    if not valid_items or not strategy_keys:
        return pd.DataFrame(), pd.DataFrame()

    detail_rows: list[dict] = []
    for gt in valid_items:
        for skey in strategy_keys:
            resp = runner(skey, gt.query, k)
            ev = evaluate_response(resp, gt, k)
            detail_rows.append(
                {
                    "Query ID": ev.query_id,
                    "Query": ev.query,
                    "Level": gt.level.capitalize(),
                    "Pipeline": ev.strategy,
                    f"Precision@{k}": ev.precision_at_k,
                    f"Recall@{k}": ev.recall_at_k,
                    "RR": ev.reciprocal_rank,
                    f"NDCG@{k}": ev.ndcg_at_k,
                    f"Hit@{k}": ev.hit_at_k,
                    "Latency (ms)": ev.latency_ms,
                    "Found / Relevant": f"{ev.relevant_found} / {ev.total_relevant}",
                    "Status": f"Error: {ev.error}" if ev.error else "OK",
                }
            )

    details_df = pd.DataFrame(detail_rows)
    if details_df.empty:
        return pd.DataFrame(), details_df

    summary_rows: list[dict] = []
    for pipeline_name, grp in details_df.groupby("Pipeline", sort=False):
        ok_grp = grp[grp["Status"] == "OK"]
        if ok_grp.empty:
            summary_rows.append(
                {
                    "Pipeline": pipeline_name,
                    "Queries Evaluated": 0,
                    f"Precision@{k}": None,
                    f"Recall@{k}": None,
                    "MRR": None,
                    f"NDCG@{k}": None,
                    f"Hit Rate@{k}": None,
                    "Avg Latency (ms)": round(float(grp["Latency (ms)"].mean()), 2),
                    "Status": "Failed",
                }
            )
        else:
            summary_rows.append(
                {
                    "Pipeline": pipeline_name,
                    "Queries Evaluated": len(ok_grp),
                    f"Precision@{k}": round(float(ok_grp[f"Precision@{k}"].mean()), 4),
                    f"Recall@{k}": round(float(ok_grp[f"Recall@{k}"].mean()), 4),
                    "MRR": round(float(ok_grp["RR"].mean()), 4),
                    f"NDCG@{k}": round(float(ok_grp[f"NDCG@{k}"].mean()), 4),
                    f"Hit Rate@{k}": round(float(ok_grp[f"Hit@{k}"].mean()), 4),
                    "Avg Latency (ms)": round(float(ok_grp["Latency (ms)"].mean()), 2),
                    "Status": "OK",
                }
            )

    summary_df = pd.DataFrame(summary_rows)
    return summary_df, details_df


def save_ground_truth(items: list[GroundTruthItem], path: Path = EVAL_STORE_PATH) -> None:
    """Persist user-curated ground-truth evaluation queries to JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = [asdict(item) for item in items]
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def load_ground_truth(path: Path = EVAL_STORE_PATH) -> list[GroundTruthItem]:
    """Load persisted ground-truth evaluation queries if available."""
    if not path.exists():
        return []
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return [GroundTruthItem(**item) for item in raw if isinstance(item, dict)]
    except Exception:
        return []
