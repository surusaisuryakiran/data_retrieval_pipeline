"""Automated end-to-end tests for loading, indexing, persistence, all 6 retrievers, comparison, and evaluation."""
from __future__ import annotations

import io
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from docx import Document as DocxDocument

from config.settings import PROVIDER_OFFLINE_TFIDF, SAMPLE_DOCS_DIR
from evaluation.comparison import build_overlap_matrix, build_rank_matrix, build_summary_table
from evaluation.metrics import (
    GroundTruthItem,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    run_benchmark_suite,
)
from modules.document_loader import load_document_from_bytes, load_document_from_path
from modules.embedding_manager import create_embeddings
from modules.text_processor import process_documents
from modules.vector_store import VectorStoreManager
from retrieval import (
    ContextualCompressionRetrieverPipeline,
    DenseRetrieverPipeline,
    HybridRetrieverPipeline,
    MMRRetrieverPipeline,
    MultiQueryRetrieverPipeline,
    SparseRetrieverPipeline,
)


def _make_docx_bytes(text: str) -> bytes:
    buf = io.BytesIO()
    d = DocxDocument()
    d.add_paragraph(text)
    tbl = d.add_table(rows=2, cols=2)
    tbl.cell(0, 0).text = "Policy Code"
    tbl.cell(0, 1).text = "Summary"
    tbl.cell(1, 0).text = "HR-TEST-99"
    tbl.cell(1, 1).text = "Employees receive wellness reimbursement of 300 USD annually."
    d.save(buf)
    return buf.getvalue()


def test_document_loading() -> list:
    docs = []
    # Load real sample docs (.md, .txt, .csv)
    for path in sorted(SAMPLE_DOCS_DIR.iterdir()):
        if path.is_file():
            res = load_document_from_path(path)
            assert res.success, f"Failed loading {path.name}: {res.error}"
            docs.extend(res.documents)

    # Test DOCX extraction (including table!)
    docx_bytes = _make_docx_bytes("Wellness program guidelines for full-time staff.")
    docx_res = load_document_from_bytes("wellness_policy.docx", docx_bytes)
    assert docx_res.success, f"DOCX load failed: {docx_res.error}"
    assert "HR-TEST-99" in docx_res.documents[0].page_content
    docs.extend(docx_res.documents)

    # Test invalid & empty uploads
    empty_res = load_document_from_bytes("empty.txt", b"")
    assert not empty_res.success and empty_res.error is not None
    bad_ext = load_document_from_bytes("archive.exe", b"binary")
    assert not bad_ext.success and "Unsupported" in (bad_ext.error or "")

    print(f"[PASS] Document loading: {len(docs)} documents loaded across MD, TXT, CSV, DOCX + error cases.")
    return docs


def test_indexing_and_all_pipelines(docs: list) -> None:
    chunks, stats = process_documents(docs, chunk_size=400, chunk_overlap=60, apply_cleaning=True)
    assert len(chunks) >= 5, f"Expected multiple chunks, got {len(chunks)}"
    assert stats.num_documents == 4

    with tempfile.TemporaryDirectory() as tmp:
        idx_dir = Path(tmp) / "faiss_idx"
        embeddings, model_name = create_embeddings(
            provider=PROVIDER_OFFLINE_TFIDF,
            corpus_texts=[c.page_content for c in chunks],
        )
        vs = VectorStoreManager(idx_dir)
        manifest = vs.build_index(
            chunks=chunks,
            embeddings=embeddings,
            provider=PROVIDER_OFFLINE_TFIDF,
            model_name=model_name,
            chunk_size=400,
            chunk_overlap=60,
        )
        assert manifest.num_chunks == len(chunks)
        assert vs.has_persisted_index()

        # Round-trip reload from disk
        vs_reloaded = VectorStoreManager(idx_dir)
        ok, msg = vs_reloaded.load()
        assert ok, f"Reload failed: {msg}"
        assert len(vs_reloaded.chunks) == len(chunks)

        # Build all 6 retrievers
        dense = DenseRetrieverPipeline(vs_reloaded)
        sparse = SparseRetrieverPipeline(vs_reloaded.chunks)
        hybrid = HybridRetrieverPipeline(dense, sparse)
        mmr = MMRRetrieverPipeline(vs_reloaded)
        multi_q = MultiQueryRetrieverPipeline(dense)
        comp = ContextualCompressionRetrieverPipeline(vs_reloaded, dense)

        query = "What is policy POL-114 and carry-over leave expiry?"
        r_dense = dense.retrieve(query, top_k=4)
        r_sparse = sparse.retrieve(query, top_k=4)
        r_hybrid = hybrid.retrieve(query, top_k=4, dense_weight=0.5, rrf_k=60)
        r_mmr = mmr.retrieve(query, top_k=4, lambda_mult=0.5)
        r_mq_fb = multi_q.retrieve(query, top_k=4, api_key=None, allow_offline_fallback=True)
        r_mq_strict = multi_q.retrieve(query, top_k=4, api_key=None, allow_offline_fallback=False)
        r_comp = comp.retrieve(query, top_k=4, threshold=0.15, use_llm=False)

        for resp in (r_dense, r_sparse, r_hybrid, r_mmr, r_mq_fb, r_comp):
            assert resp.error is None, f"{resp.display_name} errored: {resp.error}"
            assert len(resp.results) > 0, f"{resp.display_name} returned empty results"

        # Strict mode without key should fail gracefully
        assert r_mq_strict.error is not None, "Strict Multi-Query without key must report error"

        # BM25 must locate exact POL-114 policy chunk at rank 1
        assert "POL-114" in r_sparse.results[0].content, "BM25 should rank POL-114 chunk #1"
        assert r_comp.results[0].original_content is not None, "Compression must keep original chunk text"
        assert len(r_mq_fb.generated_queries) >= 1, "Multi-query fallback should emit variants"

        # Verify DOCX table retrieval works too
        r_docx = sparse.retrieve("HR-TEST-99 wellness reimbursement", top_k=2)
        assert "HR-TEST-99" in r_docx.results[0].content

        # Comparison analytics
        all_res = [r_dense, r_sparse, r_hybrid, r_mmr, r_mq_fb, r_comp]
        summary_df = build_summary_table(all_res)
        jaccard_df, shared_df = build_overlap_matrix(all_res)
        rank_df = build_rank_matrix(all_res)
        assert len(summary_df) == 6
        assert jaccard_df.shape == (6, 6)
        assert shared_df.shape == (6, 6)
        assert not rank_df.empty

        # Evaluation metrics exact math sanity checks
        assert abs(precision_at_k(["a", "b", "c", "d"], {"a", "c"}, 4) - 0.5) < 1e-9
        assert abs(recall_at_k(["a", "b", "c", "d"], {"a", "c", "e"}, 4) - (2 / 3)) < 1e-9
        assert abs(reciprocal_rank(["x", "a", "b"], {"a"}, 4) - 0.5) < 1e-9
        assert abs(ndcg_at_k(["a", "b"], {"a", "b"}, 2) - 1.0) < 1e-9

        # Run real benchmark suite
        gt_items = [
            GroundTruthItem(
                query_id="Q01",
                query="policy POL-114 carry-over",
                relevant_sources=["acme_handbook.md"],
                level="document",
            ),
            GroundTruthItem(
                query_id="Q02",
                query="Reciprocal Rank Fusion RRF",
                relevant_sources=["rag_architecture_guide.txt"],
                level="document",
            ),
        ]
        pipeline_map = {
            "dense": lambda q, k: dense.retrieve(q, k),
            "sparse": lambda q, k: sparse.retrieve(q, k),
            "hybrid": lambda q, k: hybrid.retrieve(q, k),
        }
        ev_sum, ev_det = run_benchmark_suite(
            gt_items,
            ["dense", "sparse", "hybrid"],
            lambda sk, q, k: pipeline_map[sk](q, k),
            k=2,
        )
        assert len(ev_sum) == 3
        assert len(ev_det) == 6
        print("[PASS] FAISS persistence, all 6 retrieval pipelines, comparison matrices, and IR metrics verified!")
        print(ev_sum.to_string(index=False))


def main() -> None:
    docs = test_document_loading()
    test_indexing_and_all_pipelines(docs)
    print("\nALL TESTS PASSED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
