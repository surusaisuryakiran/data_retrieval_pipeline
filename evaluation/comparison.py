"""Side-by-side comparison analytics across multiple retrieval pipelines."""
from __future__ import annotations

import pandas as pd

from retrieval.base import PipelineResponse


def build_summary_table(responses: list[PipelineResponse]) -> pd.DataFrame:
    """Build a summary DataFrame comparing key operational stats per pipeline."""
    rows: list[dict] = []
    for resp in responses:
        top_score = resp.results[0].score if resp.results else None
        score_label = resp.results[0].score_label if resp.results else "—"
        avg_score = (
            round(sum(r.score for r in resp.results) / len(resp.results), 4)
            if resp.results
            else None
        )
        rows.append(
            {
                "Pipeline": resp.display_name,
                "Chunks Retrieved": len(resp.results),
                "Unique Docs": len(resp.unique_sources),
                "Top Score": top_score,
                "Avg Score": avg_score,
                "Score Type": score_label,
                "Latency (ms)": resp.latency_ms,
                "Compression Saved (%)": resp.compressed_ratio,
                "Status": "Error" if resp.error else "OK",
            }
        )
    return pd.DataFrame(rows)


def build_overlap_matrix(responses: list[PipelineResponse]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute Jaccard overlap (%) and exact shared-chunk counts across pipelines."""
    valid = [r for r in responses if not r.error]
    names = [r.display_name for r in valid]
    id_sets = [set(r.chunk_ids) for r in valid]

    jaccard_data: list[list[float]] = []
    shared_data: list[list[int]] = []

    for i in range(len(valid)):
        j_row: list[float] = []
        s_row: list[int] = []
        for j in range(len(valid)):
            inter = len(id_sets[i] & id_sets[j])
            union = len(id_sets[i] | id_sets[j])
            j_row.append(round((inter / union) * 100.0, 1) if union > 0 else 0.0)
            s_row.append(inter)
        jaccard_data.append(j_row)
        shared_data.append(s_row)

    jaccard_df = pd.DataFrame(jaccard_data, index=names, columns=names)
    shared_df = pd.DataFrame(shared_data, index=names, columns=names)
    return jaccard_df, shared_df


def build_rank_matrix(responses: list[PipelineResponse]) -> pd.DataFrame:
    """Create a table showing the rank of every retrieved chunk across all pipelines."""
    valid = [r for r in responses if not r.error and r.results]
    if not valid:
        return pd.DataFrame()

    all_chunks: dict[str, str] = {}
    for resp in valid:
        for res in resp.results:
            all_chunks[res.chunk_id] = res.source

    rows: list[dict] = []
    for cid, source in sorted(all_chunks.items()):
        row: dict[str, object] = {"Chunk ID": cid, "Source": source}
        ranks_present = 0
        for resp in valid:
            match = next((r for r in resp.results if r.chunk_id == cid), None)
            if match is not None:
                row[resp.display_name] = f"#{match.rank} ({match.score:.4f})"
                ranks_present += 1
            else:
                row[resp.display_name] = "—"
        row["Appears In"] = f"{ranks_present}/{len(valid)}"
        rows.append(row)

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(by=["Appears In", "Chunk ID"], ascending=[False, True]).reset_index(
            drop=True
        )
    return df
