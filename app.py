"""Intelligent Document Retrieval System - Multiple Retrieval Pipelines (Streamlit App)."""
from __future__ import annotations

import json
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from config.settings import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_COMPRESSION_THRESHOLD,
    DEFAULT_DENSE_WEIGHT,
    DEFAULT_LLM_MODEL,
    DEFAULT_MMR_LAMBDA,
    DEFAULT_RRF_K,
    DEFAULT_TOP_K,
    EMBEDDING_OPTIONS,
    INDEX_DIR,
    MAX_CHUNK_SIZE,
    MIN_CHUNK_SIZE,
    PROVIDER_GEMINI,
    PROVIDER_OFFLINE_TFIDF,
    PROVIDER_SENTENCE_TRANSFORMERS,
    SAMPLE_DOCS_DIR,
    SUPPORTED_EXTENSIONS,
    UPLOADS_DIR,
    get_api_key,
)
from evaluation.comparison import (
    build_overlap_matrix,
    build_rank_matrix,
    build_summary_table,
)
from evaluation.metrics import (
    GroundTruthItem,
    load_ground_truth,
    run_benchmark_suite,
    save_ground_truth,
)
from modules.document_loader import (
    LoadResult,
    load_document_from_bytes,
    load_document_from_path,
    save_uploaded_file,
)
from modules.embedding_manager import (
    create_embeddings,
    is_sentence_transformers_available,
)
from modules.text_processor import ProcessingStats, process_documents
from modules.vector_store import VectorStoreManager
from retrieval import (
    PIPELINE_REGISTRY,
    ContextualCompressionRetrieverPipeline,
    DenseRetrieverPipeline,
    HybridRetrieverPipeline,
    MMRRetrieverPipeline,
    MultiQueryRetrieverPipeline,
    PipelineResponse,
    SparseRetrieverPipeline,
)
from utils.gemini_client import generate_grounded_answer, is_gemini_configured
from utils.helpers import (
    compute_corpus_fingerprint,
    format_chars,
    highlight_terms_html,
)

# --------------------------------------------------------------------------- #
# Page Config & Custom CSS
# --------------------------------------------------------------------------- #
st.set_page_config(
    page_title="Intelligent Document Retrieval System",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
        max-width: 1380px;
    }
    .hero-banner {
        background: linear-gradient(135deg, #1E293B 0%, #312E81 60%, #4338CA 100%);
        color: #FFFFFF;
        padding: 1.65rem 2rem;
        border-radius: 14px;
        margin-bottom: 1.25rem;
        box-shadow: 0 8px 24px rgba(15, 23, 42, 0.12);
    }
    .hero-banner h1 {
        color: #FFFFFF !important;
        margin: 0 0 0.35rem 0;
        font-size: 1.85rem;
        font-weight: 700;
        letter-spacing: -0.02em;
    }
    .hero-banner p {
        color: #E2E8F0;
        margin: 0;
        font-size: 0.98rem;
        line-height: 1.5;
    }
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 1.05rem 1.2rem;
        box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04);
        height: 100%;
    }
    .kpi-label {
        color: #64748B;
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin-bottom: 0.25rem;
    }
    .kpi-value {
        color: #0F172A;
        font-size: 1.65rem;
        font-weight: 700;
        line-height: 1.2;
    }
    .kpi-sub {
        color: #64748B;
        font-size: 0.8rem;
        margin-top: 0.2rem;
    }
    .status-pill {
        display: inline-block;
        padding: 0.2rem 0.6rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
    }
    .pill-ok { background: #DCFCE7; color: #166534; }
    .pill-warn { background: #FEF3C7; color: #92400E; }
    .pill-info { background: #E0E7FF; color: #3730A3; }
    .pill-err { background: #FEE2E2; color: #991B1B; }
    .chunk-box {
        background: #F8FAFC;
        border: 1px solid #CBD5E1;
        border-left: 4px solid #4F46E5;
        border-radius: 8px;
        padding: 0.85rem 1rem;
        font-size: 0.9rem;
        line-height: 1.55;
        color: #1E293B;
        margin-top: 0.35rem;
        margin-bottom: 0.5rem;
    }
    .compressed-box {
        background: #F0FDF4;
        border: 1px solid #BBF7D0;
        border-left: 4px solid #16A34A;
        border-radius: 8px;
        padding: 0.85rem 1rem;
        font-size: 0.9rem;
        line-height: 1.55;
        color: #14532D;
        margin-top: 0.35rem;
    }
    .answer-box {
        background: linear-gradient(180deg, #EEF2FF 0%, #FFFFFF 100%);
        border: 1px solid #C7D2FE;
        border-left: 5px solid #4F46E5;
        border-radius: 10px;
        padding: 1.15rem 1.35rem;
        margin-top: 0.6rem;
        margin-bottom: 1rem;
        line-height: 1.6;
    }
    .section-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 1.15rem 1.3rem;
        margin-bottom: 1rem;
    }
    .query-chip {
        display: inline-block;
        background: #EEF2FF;
        color: #3730A3;
        border: 1px solid #C7D2FE;
        border-radius: 999px;
        padding: 0.22rem 0.7rem;
        font-size: 0.82rem;
        margin: 0.18rem 0.25rem 0.18rem 0;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Session State Initialization
# --------------------------------------------------------------------------- #
def _init_session_state() -> None:
    defaults: dict[str, Any] = {
        "nav_page": "Home Dashboard",
        "loaded_results": {},  # filename -> LoadResult
        "chunks": [],
        "processing_stats": None,
        "vector_store": VectorStoreManager(INDEX_DIR),
        "sparse_retriever": None,
        "active_api_key": "",
        "chunk_size": DEFAULT_CHUNK_SIZE,
        "chunk_overlap": DEFAULT_CHUNK_OVERLAP,
        "apply_cleaning": True,
        "embedding_provider": PROVIDER_OFFLINE_TFIDF,
        "last_index_signature": None,
        "last_playground_results": {},
        "last_playground_query": "",
        "last_generated_answer": None,
        "last_comparison_results": [],
        "last_comparison_query": "",
        "ground_truth": load_ground_truth(),
        "eval_summary_df": None,
        "eval_details_df": None,
        "eval_k": DEFAULT_TOP_K,
        "startup_load_attempted": False,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val

    # Auto-restore persisted FAISS index once per session
    if not st.session_state.startup_load_attempted:
        st.session_state.startup_load_attempted = True
        vs: VectorStoreManager = st.session_state.vector_store
        if vs.has_persisted_index():
            loaded, msg = vs.load(api_key=get_effective_api_key())
            if loaded and vs.manifest is not None:
                st.session_state.chunks = list(vs.chunks)
                st.session_state.sparse_retriever = SparseRetrieverPipeline(vs.chunks)
                st.session_state.chunk_size = vs.manifest.chunk_size
                st.session_state.chunk_overlap = vs.manifest.chunk_overlap
                st.session_state.embedding_provider = vs.manifest.embedding_provider
                st.session_state.last_index_signature = (
                    vs.manifest.corpus_fingerprint,
                    vs.manifest.chunk_size,
                    vs.manifest.chunk_overlap,
                    vs.manifest.embedding_provider,
                )
                st.session_state.startup_notice = msg
            else:
                st.session_state.startup_notice = None
                st.session_state.startup_error = msg


def get_effective_api_key() -> str | None:
    session_key = (st.session_state.get("active_api_key") or "").strip()
    return get_api_key(session_key if session_key else None)


def get_all_loaded_documents() -> list:
    docs = []
    for res in st.session_state.loaded_results.values():
        if res.success:
            docs.extend(res.documents)
    return docs


def get_doc_summaries() -> list[dict[str, Any]]:
    vs: VectorStoreManager = st.session_state.vector_store
    if st.session_state.loaded_results:
        return [
            {
                "source": r.filename,
                "file_type": r.file_type.upper(),
                "pages": r.page_count,
                "chars": r.total_chars,
                "size_kb": round(r.file_size_bytes / 1024, 1),
            }
            for r in st.session_state.loaded_results.values()
            if r.success
        ]
    if vs.manifest and vs.manifest.documents:
        return vs.manifest.documents
    return []


def compute_current_corpus_fingerprint() -> str:
    entries = [
        (r.filename, r.file_hash)
        for r in st.session_state.loaded_results.values()
        if r.success
    ]
    return compute_corpus_fingerprint(entries)


def execute_strategy(
    strategy_key: str,
    query: str,
    top_k: int,
    params: dict[str, Any] | None = None,
) -> PipelineResponse:
    """Instantiate and run any of the 6 retrieval pipelines on the shared indexed corpus."""
    params = params or {}
    vs: VectorStoreManager = st.session_state.vector_store
    sparse: SparseRetrieverPipeline | None = st.session_state.sparse_retriever

    if not vs.is_ready:
        return PipelineResponse(
            strategy=strategy_key,
            display_name=PIPELINE_REGISTRY.get(strategy_key, {}).get("name", strategy_key),
            query=query,
            error="No index is currently built. Upload documents and build the FAISS index first.",
        )

    if sparse is None:
        sparse = SparseRetrieverPipeline(vs.chunks)
        st.session_state.sparse_retriever = sparse

    dense = DenseRetrieverPipeline(vs)
    api_key = get_effective_api_key()

    if strategy_key == "dense":
        return dense.retrieve(query, top_k=top_k)
    if strategy_key == "sparse":
        return sparse.retrieve(query, top_k=top_k)
    if strategy_key == "hybrid":
        return HybridRetrieverPipeline(dense, sparse).retrieve(
            query,
            top_k=top_k,
            dense_weight=float(params.get("dense_weight", DEFAULT_DENSE_WEIGHT)),
            rrf_k=int(params.get("rrf_k", DEFAULT_RRF_K)),
        )
    if strategy_key == "mmr":
        return MMRRetrieverPipeline(vs).retrieve(
            query,
            top_k=top_k,
            lambda_mult=float(params.get("lambda_mult", DEFAULT_MMR_LAMBDA)),
            fetch_k=params.get("fetch_k"),
        )
    if strategy_key == "multi_query":
        return MultiQueryRetrieverPipeline(dense).retrieve(
            query,
            top_k=top_k,
            num_queries=int(params.get("num_queries", 3)),
            api_key=api_key,
            allow_offline_fallback=bool(params.get("allow_offline_fallback", True)),
        )
    if strategy_key == "compression":
        return ContextualCompressionRetrieverPipeline(vs, dense).retrieve(
            query,
            top_k=top_k,
            initial_fetch_multiplier=int(params.get("fetch_multiplier", 2)),
            threshold=float(params.get("threshold", DEFAULT_COMPRESSION_THRESHOLD)),
            use_llm=bool(params.get("use_llm_compression", False)),
            api_key=api_key,
        )

    return PipelineResponse(
        strategy=strategy_key,
        display_name=strategy_key,
        query=query,
        error=f"Unknown retrieval strategy '{strategy_key}'.",
    )


def load_sample_corpus_and_index() -> tuple[int, str]:
    """Load real sample documents from data/sample_docs, chunk, embed, and index."""
    sample_files = sorted(
        p for p in SAMPLE_DOCS_DIR.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    if not sample_files:
        return 0, "No sample documents found in data/sample_docs."

    loaded_count = 0
    for path in sample_files:
        res = load_document_from_path(path)
        st.session_state.loaded_results[res.filename] = res
        if res.success:
            loaded_count += 1

    docs = get_all_loaded_documents()
    chunks, stats = process_documents(
        docs,
        chunk_size=st.session_state.chunk_size,
        chunk_overlap=st.session_state.chunk_overlap,
        apply_cleaning=st.session_state.apply_cleaning,
    )
    provider = st.session_state.embedding_provider
    # Force offline provider automatically if Gemini selected without a key
    if provider == PROVIDER_GEMINI and not is_gemini_configured(get_effective_api_key()):
        provider = PROVIDER_OFFLINE_TFIDF
        st.session_state.embedding_provider = provider

    embeddings, model_name = create_embeddings(
        provider=provider,
        api_key=get_effective_api_key(),
        corpus_texts=[c.page_content for c in chunks],
    )
    vs: VectorStoreManager = st.session_state.vector_store
    fp = compute_current_corpus_fingerprint()
    vs.build_index(
        chunks=chunks,
        embeddings=embeddings,
        provider=provider,
        model_name=model_name,
        chunk_size=stats.chunk_size,
        chunk_overlap=stats.chunk_overlap,
        doc_summaries=get_doc_summaries(),
        corpus_fingerprint=fp,
    )
    st.session_state.chunks = chunks
    st.session_state.processing_stats = stats
    st.session_state.sparse_retriever = SparseRetrieverPipeline(chunks)
    st.session_state.last_index_signature = (
        fp,
        stats.chunk_size,
        stats.chunk_overlap,
        provider,
    )
    return loaded_count, f"Loaded {loaded_count} sample documents and indexed {len(chunks)} chunks with {model_name}."


def render_kpi_card(label: str, value: str, sub: str = "") -> str:
    return f"""
    <div class="kpi-card">
        <div class="kpi-label">{label}</div>
        <div class="kpi-value">{value}</div>
        <div class="kpi-sub">{sub}</div>
    </div>
    """


def render_architecture_svg() -> str:
    """Clean inline SVG RAG multi-pipeline architecture diagram."""
    return """
    <div style="background:#FFFFFF;border:1px solid #E2E8F0;border-radius:12px;padding:1.1rem;overflow-x:auto;">
      <svg viewBox="0 0 980 230" width="100%" height="230" xmlns="http://www.w3.org/2000/svg" style="font-family:Inter,Segoe UI,sans-serif;">
        <defs>
          <marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="#64748B"/>
          </marker>
        </defs>
        <!-- Stage 1: Documents -->
        <rect x="14" y="65" width="135" height="92" rx="10" fill="#EEF2FF" stroke="#4F46E5" stroke-width="1.8"/>
        <text x="81" y="96" text-anchor="middle" font-size="13" font-weight="700" fill="#1E1B4B">1. Documents</text>
        <text x="81" y="116" text-anchor="middle" font-size="10.5" fill="#4338CA">PDF · TXT · DOCX</text>
        <text x="81" y="132" text-anchor="middle" font-size="10.5" fill="#4338CA">CSV · Markdown</text>

        <line x1="149" y1="111" x2="180" y2="111" stroke="#64748B" stroke-width="1.8" marker-end="url(#arrow)"/>

        <!-- Stage 2: Process & Chunk -->
        <rect x="184" y="65" width="142" height="92" rx="10" fill="#F0F9FF" stroke="#0284C7" stroke-width="1.8"/>
        <text x="255" y="96" text-anchor="middle" font-size="13" font-weight="700" fill="#0C4A6E">2. Process</text>
        <text x="255" y="116" text-anchor="middle" font-size="10.5" fill="#0369A1">Clean &amp; Normalize</text>
        <text x="255" y="132" text-anchor="middle" font-size="10.5" fill="#0369A1">Overlap Chunking</text>

        <line x1="326" y1="90" x2="364" y2="62" stroke="#64748B" stroke-width="1.6" marker-end="url(#arrow)"/>
        <line x1="326" y1="132" x2="364" y2="160" stroke="#64748B" stroke-width="1.6" marker-end="url(#arrow)"/>

        <!-- Stage 3A: FAISS Vector Store -->
        <rect x="368" y="20" width="152" height="72" rx="10" fill="#ECFEFF" stroke="#0891B2" stroke-width="1.8"/>
        <text x="444" y="48" text-anchor="middle" font-size="12.5" font-weight="700" fill="#164E63">FAISS Index</text>
        <text x="444" y="66" text-anchor="middle" font-size="10" fill="#0E7490">Dense Embeddings</text>
        <text x="444" y="80" text-anchor="middle" font-size="9.5" fill="#0E7490">(Offline / Gemini / ST)</text>

        <!-- Stage 3B: BM25 Index -->
        <rect x="368" y="130" width="152" height="72" rx="10" fill="#FEFCE8" stroke="#CA8A04" stroke-width="1.8"/>
        <text x="444" y="158" text-anchor="middle" font-size="12.5" font-weight="700" fill="#713F12">BM25 Index</text>
        <text x="444" y="176" text-anchor="middle" font-size="10" fill="#854D0E">Lexical Term Frequency</text>
        <text x="444" y="190" text-anchor="middle" font-size="9.5" fill="#854D0E">(Codes, IDs, Keywords)</text>

        <line x1="520" y1="56" x2="558" y2="95" stroke="#64748B" stroke-width="1.6" marker-end="url(#arrow)"/>
        <line x1="520" y1="166" x2="558" y2="128" stroke="#64748B" stroke-width="1.6" marker-end="url(#arrow)"/>

        <!-- Stage 4: 6 Retrieval Pipelines -->
        <rect x="562" y="16" width="196" height="196" rx="10" fill="#FFFFFF" stroke="#4F46E5" stroke-width="2"/>
        <text x="660" y="38" text-anchor="middle" font-size="12.5" font-weight="700" fill="#1E1B4B">4. Retrieval Pipelines</text>
        <rect x="576" y="48" width="168" height="22" rx="5" fill="#EEF2FF"/>
        <text x="660" y="63" text-anchor="middle" font-size="10.5" fill="#3730A3">Dense Vector (FAISS)</text>
        <rect x="576" y="74" width="168" height="22" rx="5" fill="#FEF9C3"/>
        <text x="660" y="89" text-anchor="middle" font-size="10.5" fill="#854D0E">Sparse Retrieval (BM25)</text>
        <rect x="576" y="100" width="168" height="22" rx="5" fill="#E0F2FE"/>
        <text x="660" y="115" text-anchor="middle" font-size="10.5" fill="#0369A1">Hybrid Retrieval (RRF)</text>
        <rect x="576" y="126" width="168" height="22" rx="5" fill="#F3E8FF"/>
        <text x="660" y="141" text-anchor="middle" font-size="10.5" fill="#6B21A8">MMR (Diversity)</text>
        <rect x="576" y="152" width="168" height="22" rx="5" fill="#FFE4E6"/>
        <text x="660" y="167" text-anchor="middle" font-size="10.5" fill="#9F1239">Multi-Query Expansion</text>
        <rect x="576" y="178" width="168" height="22" rx="5" fill="#DCFCE7"/>
        <text x="660" y="193" text-anchor="middle" font-size="10.5" fill="#166534">Contextual Compression</text>

        <line x1="758" y1="80" x2="792" y2="62" stroke="#64748B" stroke-width="1.6" marker-end="url(#arrow)"/>
        <line x1="758" y1="145" x2="792" y2="162" stroke="#64748B" stroke-width="1.6" marker-end="url(#arrow)"/>

        <!-- Stage 5A: Evaluation -->
        <rect x="796" y="20" width="168" height="72" rx="10" fill="#F8FAFC" stroke="#475569" stroke-width="1.8"/>
        <text x="880" y="47" text-anchor="middle" font-size="12.5" font-weight="700" fill="#0F172A">5A. Evaluate</text>
        <text x="880" y="65" text-anchor="middle" font-size="10" fill="#334155">P@K · R@K · MRR</text>
        <text x="880" y="80" text-anchor="middle" font-size="10" fill="#334155">NDCG@K · Latency</text>

        <!-- Stage 5B: Optional Gemini Generation -->
        <rect x="796" y="130" width="168" height="72" rx="10" fill="#ECFDF5" stroke="#059669" stroke-width="1.8"/>
        <text x="880" y="157" text-anchor="middle" font-size="12.5" font-weight="700" fill="#064E3B">5B. Generate</text>
        <text x="880" y="175" text-anchor="middle" font-size="10" fill="#047857">Optional Gemini LLM</text>
        <text x="880" y="190" text-anchor="middle" font-size="10" fill="#047857">Grounded Cited Answer</text>
      </svg>
    </div>
    """


def render_result_card(res, query: str, show_compression_diff: bool = False) -> None:
    """Render an expandable retrieved chunk card with metadata and highlights."""
    page_info = f" · Page {res.metadata['page']}" if res.metadata.get("page") else ""
    title = (
        f"#{res.rank}  |  {res.source}{page_info}  ·  `{res.chunk_id}`  "
        f"—  {res.score_label}: **{res.score:.4f}**"
    )
    with st.expander(title, expanded=(res.rank <= 2)):
        meta_cols = st.columns([2, 2, 2, 2])
        meta_cols[0].caption(f"**Source:** {res.source}")
        meta_cols[1].caption(f"**Chunk ID:** `{res.chunk_id}`")
        meta_cols[2].caption(f"**Length:** {res.metadata.get('char_count', len(res.content))} chars")
        meta_cols[3].caption(f"**Type:** {str(res.metadata.get('file_type', 'txt')).upper()}")

        # Extra pipeline-specific telemetry
        if res.extra:
            badges = []
            if "dense_rank" in res.extra or "sparse_rank" in res.extra:
                dr = res.extra.get("dense_rank", "—")
                sr = res.extra.get("sparse_rank", "—")
                badges.append(f"Dense rank: **#{dr}**" if dr != "—" else "Dense rank: **—**")
                badges.append(f"BM25 rank: **#{sr}**" if sr != "—" else "BM25 rank: **—**")
            if "matched_terms" in res.extra and res.extra["matched_terms"]:
                badges.append(
                    "Matched terms: " + ", ".join(f"`{t}`" for t in res.extra["matched_terms"][:10])
                )
            if "mmr_score" in res.extra:
                badges.append(f"MMR score: **{res.extra['mmr_score']:.4f}**")
                badges.append(f"Max redundancy: **{res.extra['max_redundancy']:.4f}**")
            if "query_hit_count" in res.extra:
                badges.append(
                    f"Matched **{res.extra['query_hit_count']}/{res.extra['total_queries_run']}** query variants"
                )
            if "reduction_pct" in res.extra:
                badges.append(
                    f"Kept **{res.extra['kept_sentences']}/{res.extra['total_sentences']}** sentences "
                    f"(**{res.extra['reduction_pct']:.1f}%** trimmed)"
                )
            if badges:
                st.markdown(" · ".join(badges))

        if show_compression_diff and res.original_content:
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Original Retrieved Chunk**")
                st.markdown(
                    f'<div class="chunk-box">{highlight_terms_html(res.original_content, query)}</div>',
                    unsafe_allow_html=True,
                )
            with c2:
                st.markdown("**Compressed Context**")
                st.markdown(
                    f'<div class="compressed-box">{highlight_terms_html(res.content, query)}</div>',
                    unsafe_allow_html=True,
                )
        else:
            st.markdown(
                f'<div class="chunk-box">{highlight_terms_html(res.content, query)}</div>',
                unsafe_allow_html=True,
            )

        if "matched_queries" in res.extra and res.extra["matched_queries"]:
            st.caption(
                "Retrieved by: " + " | ".join(f'"{q}"' for q in res.extra["matched_queries"])
            )


# --------------------------------------------------------------------------- #
# Initialize State & Sidebar
# --------------------------------------------------------------------------- #
_init_session_state()

NAV_ITEMS = [
    "Home Dashboard",
    "Upload Documents",
    "Document Processing",
    "Retrieval Playground",
    "Pipeline Comparison",
    "Evaluation Dashboard",
    "About Project",
]

with st.sidebar:
    st.markdown("## 🔎 RAG Retrieval Lab")
    st.caption("Multi-Pipeline Document Retrieval")

    selected_page = st.radio(
        "Navigation",
        NAV_ITEMS,
        index=NAV_ITEMS.index(st.session_state.nav_page)
        if st.session_state.nav_page in NAV_ITEMS
        else 0,
        label_visibility="collapsed",
    )
    st.session_state.nav_page = selected_page

    st.divider()
    vs: VectorStoreManager = st.session_state.vector_store
    gemini_ready = is_gemini_configured(get_effective_api_key())

    st.markdown("**System Status**")
    if vs.is_ready and vs.manifest is not None:
        st.markdown(
            f'<span class="status-pill pill-ok">● Index Ready</span> &nbsp; '
            f'<small>{vs.manifest.num_chunks} chunks · {vs.manifest.num_documents} docs</small>',
            unsafe_allow_html=True,
        )
        st.caption(f"Embedder: `{vs.manifest.embedding_model}`")
    else:
        st.markdown(
            '<span class="status-pill pill-warn">● No Index Built</span>',
            unsafe_allow_html=True,
        )

    if gemini_ready:
        st.markdown(
            f'<span class="status-pill pill-info">● Gemini API Ready</span> &nbsp; '
            f'<small>`{DEFAULT_LLM_MODEL}`</small>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<span class="status-pill pill-warn">● Offline Mode</span> &nbsp; '
            '<small>Gemini optional</small>',
            unsafe_allow_html=True,
        )

    with st.expander("🔑 Gemini API Key (Optional)"):
        api_input = st.text_input(
            "GOOGLE_API_KEY",
            value=st.session_state.active_api_key,
            type="password",
            placeholder="AIza...",
            help="Stored only in this session. Overrides .env when provided.",
        )
        st.session_state.active_api_key = api_input
        if api_input.strip():
            st.success("Session API key set.")
        elif gemini_ready:
            st.info("Using key from environment / `.env`.")
        else:
            st.caption("Leave blank to run offline with BM25, Local Embeddings, Hybrid, MMR & Extractive Compression.")


# --------------------------------------------------------------------------- #
# PAGE 1: HOME DASHBOARD
# --------------------------------------------------------------------------- #
if selected_page == "Home Dashboard":
    st.markdown(
        """
        <div class="hero-banner">
            <h1>Intelligent Document Retrieval System</h1>
            <p>
                Interactive RAG workbench to upload multi-format documents, build a persistent FAISS + BM25 index,
                and compare six production retrieval pipelines with real evaluation metrics and optional Google Gemini generation.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.session_state.get("startup_notice"):
        st.info(f"Restored persisted workspace: {st.session_state.startup_notice}")
        st.session_state.startup_notice = None

    num_docs = vs.manifest.num_documents if vs.manifest else len(
        [r for r in st.session_state.loaded_results.values() if r.success]
    )
    num_chunks = vs.manifest.num_chunks if vs.manifest else len(st.session_state.chunks)
    status_text = "Indexed & Ready" if vs.is_ready else "Awaiting Docs"
    status_sub = f"FAISS dim={vs.manifest.embedding_dim}" if vs.manifest else "Upload or load sample"

    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(
        render_kpi_card("Uploaded Documents", str(num_docs), "PDF, TXT, DOCX, CSV, MD"),
        unsafe_allow_html=True,
    )
    c2.markdown(
        render_kpi_card("Indexed Chunks", str(num_chunks), f"Chunk size: {st.session_state.chunk_size}"),
        unsafe_allow_html=True,
    )
    c3.markdown(
        render_kpi_card("Retrieval Pipelines", str(len(PIPELINE_REGISTRY)), "Dense · BM25 · Hybrid · MMR · MQ · CC"),
        unsafe_allow_html=True,
    )
    c4.markdown(
        render_kpi_card("System Status", status_text, status_sub),
        unsafe_allow_html=True,
    )

    st.markdown("### System Architecture")
    st.markdown(render_architecture_svg(), unsafe_allow_html=True)

    st.markdown("### Quick Start")
    qa1, qa2, qa3 = st.columns([1.2, 1, 1])
    with qa1:
        if st.button("Load Sample Corpus & Build Index", type="primary", width="stretch"):
            with st.spinner("Loading sample documents, chunking, and building FAISS + BM25 index..."):
                try:
                    cnt, msg = load_sample_corpus_and_index()
                    if cnt > 0:
                        st.success(msg)
                        st.rerun()
                    else:
                        st.warning(msg)
                except Exception as exc:
                    st.error(f"Failed to load sample corpus: {exc}")
    with qa2:
        if st.button("Go to Upload Documents", width="stretch"):
            st.session_state.nav_page = "Upload Documents"
            st.rerun()
    with qa3:
        if st.button("Open Retrieval Playground", width="stretch"):
            st.session_state.nav_page = "Retrieval Playground"
            st.rerun()

    st.markdown("### Available Retrieval Pipelines")
    cols = st.columns(3)
    for idx, (key, meta) in enumerate(PIPELINE_REGISTRY.items()):
        badge_cls = "pill-warn" if meta["requires_gemini"] else "pill-ok"
        badge_txt = "Gemini Optional (Fallback Ready)" if meta["requires_gemini"] else "Works Offline"
        with cols[idx % 3]:
            st.markdown(
                f"""
                <div class="section-card" style="min-height:138px;">
                    <div style="font-weight:700;color:#0F172A;font-size:1rem;">{meta['name']}</div>
                    <div style="margin:0.35rem 0;">
                        <span class="status-pill pill-info">{meta['category']}</span>
                        <span class="status-pill {badge_cls}">{badge_txt}</span>
                    </div>
                    <div style="color:#475569;font-size:0.86rem;line-height:1.45;">{meta['description']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


# --------------------------------------------------------------------------- #
# PAGE 2: UPLOAD DOCUMENTS
# --------------------------------------------------------------------------- #
elif selected_page == "Upload Documents":
    st.title("Upload Documents")
    st.caption(
        "Drag and drop one or multiple documents (`PDF`, `TXT`, `DOCX`, `CSV`, `Markdown`). "
        "Files are extracted, validated, and stored locally in `data/uploads/`."
    )

    col_up, col_sample = st.columns([3, 1.2])
    with col_up:
        uploaded_files = st.file_uploader(
            "Choose documents",
            type=[ext.lstrip(".") for ext in SUPPORTED_EXTENSIONS],
            accept_multiple_files=True,
            help="Empty, corrupted, or unsupported files are handled gracefully.",
        )
    with col_sample:
        st.markdown("<div style='height:1.65rem'></div>", unsafe_allow_html=True)
        if st.button("Load 3 Sample Docs", width="stretch"):
            with st.spinner("Loading sample documents..."):
                sample_files = sorted(
                    p
                    for p in SAMPLE_DOCS_DIR.iterdir()
                    if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
                )
                for path in sample_files:
                    res = load_document_from_path(path)
                    st.session_state.loaded_results[res.filename] = res
                    save_uploaded_file(path.name, path.read_bytes(), UPLOADS_DIR)
            st.success(f"Loaded {len(sample_files)} sample document(s). Proceed to Document Processing to index.")
            st.rerun()

    if uploaded_files:
        progress = st.progress(0.0, text="Reading uploaded files...")
        new_count = 0
        warn_msgs = []
        err_msgs = []

        for idx, uf in enumerate(uploaded_files, start=1):
            raw = uf.getvalue()
            res: LoadResult = load_document_from_bytes(uf.name, raw)
            existing: LoadResult | None = st.session_state.loaded_results.get(res.filename)
            if existing is None or existing.file_hash != res.file_hash:
                st.session_state.loaded_results[res.filename] = res
                if res.success:
                    save_uploaded_file(res.filename, raw, UPLOADS_DIR)
                    new_count += 1
            if res.error:
                err_msgs.append(f"**{res.filename}**: {res.error}")
            elif res.warning:
                warn_msgs.append(f"**{res.filename}**: {res.warning}")
            progress.progress(idx / len(uploaded_files), text=f"Processed {uf.name} ({idx}/{len(uploaded_files)})")

        progress.empty()
        if new_count > 0:
            st.success(f"Successfully processed {new_count} new/updated file(s). Open **Document Processing** to chunk and index them.")
        for w in warn_msgs:
            st.warning(w)
        for e in err_msgs:
            st.error(e)

    st.divider()
    st.subheader("Uploaded Document Registry")

    loaded_map: dict[str, LoadResult] = st.session_state.loaded_results
    if not loaded_map:
        st.info("No documents uploaded in this session yet. Upload files above or click **Load 3 Sample Docs**.")
    else:
        rows = []
        total_chars = 0
        for name, res in loaded_map.items():
            total_chars += res.total_chars
            status = "Ready" if res.success else ("Warning" if res.warning else "Error")
            rows.append(
                {
                    "Document": name,
                    "Format": res.file_type.upper(),
                    "Pages": res.page_count,
                    "Characters": res.total_chars,
                    "Size (KB)": round(res.file_size_bytes / 1024, 1),
                    "Status": status,
                    "Notes": res.error or res.warning or "OK",
                }
            )
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

        m1, m2, m3 = st.columns(3)
        valid_docs = sum(1 for r in loaded_map.values() if r.success)
        m1.metric("Valid Documents", valid_docs)
        m2.metric("Total Extracted Characters", format_chars(total_chars))
        m3.metric("Total Files Tracked", len(loaded_map))

        # Preview & delete controls
        with st.expander("Preview Extracted Text"):
            valid_names = [n for n, r in loaded_map.items() if r.success]
            if valid_names:
                chosen = st.selectbox("Select document", valid_names)
                preview_text = "\n\n---\n\n".join(
                    d.page_content for d in loaded_map[chosen].documents
                )
                st.text_area(
                    f"Extracted content ({chosen})",
                    value=preview_text[:6000] + ("\n\n...[truncated preview]..." if len(preview_text) > 6000 else ""),
                    height=260,
                    disabled=True,
                )

        c_rm, c_clr, c_next = st.columns([2, 1, 1.2])
        with c_rm:
            rm_target = st.selectbox("Remove a document", ["—"] + list(loaded_map.keys()), label_visibility="collapsed")
        with c_clr:
            if st.button("Remove Selected", width="stretch", disabled=(rm_target == "—")):
                loaded_map.pop(rm_target, None)
                st.rerun()
        with c_next:
            if st.button("Next: Process & Index →", type="primary", width="stretch"):
                st.session_state.nav_page = "Document Processing"
                st.rerun()

        if st.button("Clear All Uploaded Docs & Persisted Index"):
            st.session_state.loaded_results = {}
            st.session_state.chunks = []
            st.session_state.processing_stats = None
            st.session_state.sparse_retriever = None
            st.session_state.last_index_signature = None
            st.session_state.vector_store.clear(delete_disk=True)
            st.success("Cleared uploaded documents and local FAISS index.")
            st.rerun()


# --------------------------------------------------------------------------- #
# PAGE 3: DOCUMENT PROCESSING
# --------------------------------------------------------------------------- #
elif selected_page == "Document Processing":
    st.title("Document Processing & Indexing")
    st.caption("Configure text cleaning, chunking parameters, and embedding model, then build the local FAISS + BM25 indexes.")

    docs = get_all_loaded_documents()
    if not docs and not vs.is_ready:
        st.warning("No documents are loaded yet. Upload files on **Upload Documents** or load the sample corpus below.")
        if st.button("Load Sample Corpus & Index Now", type="primary"):
            with st.spinner("Processing sample documents..."):
                cnt, msg = load_sample_corpus_and_index()
            st.success(msg)
            st.rerun()
        st.stop()

    with st.form("processing_config_form"):
        c1, c2, c3 = st.columns(3)
        chunk_size = c1.slider(
            "Chunk Size (characters)",
            min_value=MIN_CHUNK_SIZE,
            max_value=MAX_CHUNK_SIZE,
            value=int(st.session_state.chunk_size),
            step=50,
        )
        max_overlap = max(0, chunk_size - 20)
        chunk_overlap = c2.slider(
            "Chunk Overlap (characters)",
            min_value=0,
            max_value=min(500, max_overlap),
            value=min(int(st.session_state.chunk_overlap), min(500, max_overlap)),
            step=10,
        )
        apply_cleaning = c3.checkbox(
            "Normalize & clean whitespace",
            value=bool(st.session_state.apply_cleaning),
            help="Removes control chars, redundant tabs/spaces, and excessive blank lines.",
        )

        # Embedding selector
        st_avail = is_sentence_transformers_available()
        gemini_avail = is_gemini_configured(get_effective_api_key())
        option_labels = {}
        option_ids = []
        for opt in EMBEDDING_OPTIONS:
            suffix = ""
            if opt["id"] == PROVIDER_GEMINI and not gemini_avail:
                suffix = " [API key missing]"
            elif opt["id"] == PROVIDER_SENTENCE_TRANSFORMERS and not st_avail:
                suffix = " [Not installed]"
            option_ids.append(opt["id"])
            option_labels[opt["id"]] = opt["label"] + suffix

        default_idx = (
            option_ids.index(st.session_state.embedding_provider)
            if st.session_state.embedding_provider in option_ids
            else 0
        )
        provider = st.selectbox(
            "Embedding Model Provider",
            options=option_ids,
            index=default_idx,
            format_func=lambda x: option_labels[x],
        )
        selected_desc = next(o["description"] for o in EMBEDDING_OPTIONS if o["id"] == provider)
        st.caption(selected_desc)

        force_rebuild = st.checkbox(
            "Force rebuild even if documents & settings are unchanged",
            value=False,
        )
        submitted = st.form_submit_button("Process Documents & Build FAISS Index", type="primary")

    if submitted:
        if not docs:
            st.error(
                "Persisted chunks are loaded, but raw uploaded files are not in this session. "
                "Upload documents again on **Upload Documents** to re-chunk with new parameters."
            )
        else:
            fp = compute_current_corpus_fingerprint()
            new_sig = (fp, chunk_size, chunk_overlap, provider)
            if (
                not force_rebuild
                and vs.is_ready
                and st.session_state.last_index_signature == new_sig
            ):
                st.info("Index is already up to date for these exact documents, chunk settings, and embedding model. Skipping redundant reprocessing.")
            else:
                if provider == PROVIDER_GEMINI and not gemini_avail:
                    st.error("Google Gemini API key is not configured. Enter it in the sidebar, set `GOOGLE_API_KEY` in `.env`, or choose **Local Offline TF-IDF + SVD**.")
                elif provider == PROVIDER_SENTENCE_TRANSFORMERS and not st_avail:
                    st.error("`sentence-transformers` is not installed. Run `pip install sentence-transformers` or choose another embedding provider.")
                else:
                    try:
                        with st.spinner("Cleaning, chunking, generating embeddings, and persisting FAISS index..."):
                            chunks, stats = process_documents(
                                docs,
                                chunk_size=chunk_size,
                                chunk_overlap=chunk_overlap,
                                apply_cleaning=apply_cleaning,
                            )
                            if not chunks:
                                st.error("No text chunks were produced from the uploaded documents.")
                            else:
                                embeddings, model_name = create_embeddings(
                                    provider=provider,
                                    api_key=get_effective_api_key(),
                                    corpus_texts=[c.page_content for c in chunks],
                                )
                                vs.build_index(
                                    chunks=chunks,
                                    embeddings=embeddings,
                                    provider=provider,
                                    model_name=model_name,
                                    chunk_size=chunk_size,
                                    chunk_overlap=chunk_overlap,
                                    doc_summaries=get_doc_summaries(),
                                    corpus_fingerprint=fp,
                                )
                                st.session_state.chunks = chunks
                                st.session_state.processing_stats = stats
                                st.session_state.sparse_retriever = SparseRetrieverPipeline(chunks)
                                st.session_state.chunk_size = chunk_size
                                st.session_state.chunk_overlap = chunk_overlap
                                st.session_state.apply_cleaning = apply_cleaning
                                st.session_state.embedding_provider = provider
                                st.session_state.last_index_signature = new_sig
                                st.success(
                                    f"Indexed **{len(chunks)} chunks** from **{stats.num_documents} document(s)** "
                                    f"using `{model_name}` and persisted to `data/index/`."
                                )
                    except Exception as exc:
                        st.error(f"Indexing failed: {exc}")

    # Display current index metrics
    if vs.is_ready and vs.manifest is not None:
        st.divider()
        st.subheader("Indexing Summary")
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Documents", vs.manifest.num_documents)
        m2.metric("Total Characters", format_chars(vs.manifest.total_chars))
        m3.metric("Generated Chunks", vs.manifest.num_chunks)
        m4.metric("Vector Dimension", vs.manifest.embedding_dim)
        m5.metric("Status", "Persisted")

        st.caption(
            f"Active index: **`{vs.manifest.embedding_model}`** · Chunk size: **{vs.manifest.chunk_size}** · "
            f"Overlap: **{vs.manifest.chunk_overlap}** · Last built: `{vs.manifest.created_at}`"
        )

        # Distribution chart
        chunk_rows = [
            {
                "Chunk ID": c.metadata.get("chunk_id", ""),
                "Source": c.metadata.get("source", "unknown"),
                "Characters": len(c.page_content),
                "Words": len(c.page_content.split()),
                "Page": c.metadata.get("page", 1),
            }
            for c in vs.chunks
        ]
        cdf = pd.DataFrame(chunk_rows)
        ch1, ch2 = st.columns(2)
        with ch1:
            fig_len = px.histogram(
                cdf,
                x="Characters",
                color="Source",
                nbins=15,
                title="Chunk Length Distribution (Characters)",
                template="plotly_white",
            )
            fig_len.update_layout(height=300, margin=dict(l=20, r=20, t=42, b=20))
            st.plotly_chart(fig_len, width="stretch")
        with ch2:
            per_doc = cdf.groupby("Source", as_index=False).size().rename(columns={"size": "Chunks"})
            fig_doc = px.bar(
                per_doc,
                x="Source",
                y="Chunks",
                color="Source",
                title="Chunks per Document",
                template="plotly_white",
            )
            fig_doc.update_layout(height=300, showlegend=False, margin=dict(l=20, r=20, t=42, b=20))
            st.plotly_chart(fig_doc, width="stretch")

        # Chunk explorer
        st.subheader("Chunk Explorer")
        f1, f2 = st.columns([1.2, 2])
        sources = sorted(cdf["Source"].unique().tolist())
        sel_src = f1.selectbox("Filter by document", ["All"] + sources)
        search_txt = f2.text_input("Filter chunks containing text", placeholder="e.g. POL-114 or stipend")

        filtered_chunks = [
            c
            for c in vs.chunks
            if (sel_src == "All" or c.metadata.get("source") == sel_src)
            and (not search_txt.strip() or search_txt.lower() in c.page_content.lower())
        ]
        st.caption(f"Showing {len(filtered_chunks)} of {len(vs.chunks)} chunk(s).")
        for chunk in filtered_chunks[:25]:
            cid = chunk.metadata.get("chunk_id", "")
            src = chunk.metadata.get("source", "")
            with st.expander(f"`{cid}` — {src} ({len(chunk.page_content)} chars)"):
                st.write(chunk.page_content)
                st.json(chunk.metadata, expanded=False)
        if len(filtered_chunks) > 25:
            st.info("Showing first 25 matching chunks. Narrow the filter to view others.")


# --------------------------------------------------------------------------- #
# PAGE 4: RETRIEVAL PLAYGROUND
# --------------------------------------------------------------------------- #
elif selected_page == "Retrieval Playground":
    st.title("Retrieval Playground")
    st.caption("Query your indexed document corpus with one or more retrieval pipelines and optionally generate a grounded answer using Gemini.")

    if not vs.is_ready:
        st.warning("No FAISS index found. Upload and index documents first — or load the sample corpus below.")
        if st.button("Load Sample Corpus & Index Now", type="primary"):
            with st.spinner("Indexing sample corpus..."):
                cnt, msg = load_sample_corpus_and_index()
            st.success(msg)
            st.rerun()
        st.stop()

    sample_queries = [
        "How many annual leave days can I carry over and when do they expire?",
        "What is policy POL-114?",
        "What equipment stipend is provided for remote work?",
        "How should security incidents be reported?",
        "Explain Reciprocal Rank Fusion in hybrid retrieval",
    ]
    st.markdown("**Try a sample query:**")
    sq_cols = st.columns(len(sample_queries))
    for i, sq in enumerate(sample_queries):
        short_label = sq[:28] + ("…" if len(sq) > 28 else "")
        if sq_cols[i].button(short_label, key=f"sq_{i}", help=sq, width="stretch"):
            st.session_state.playground_query_input = sq

    query = st.text_input(
        "Enter your natural-language query",
        value=st.session_state.get("playground_query_input", ""),
        placeholder="e.g., How many paid sick days do employees get and is a doctor note needed?",
        key="playground_query_input",
    )

    c1, c2 = st.columns([2.2, 1])
    selected_strategies = c1.multiselect(
        "Select retrieval pipeline(s)",
        options=list(PIPELINE_REGISTRY.keys()),
        default=["hybrid", "dense"],
        format_func=lambda k: PIPELINE_REGISTRY[k]["name"],
    )
    top_k = c2.slider(
        "Top-K results",
        min_value=1,
        max_value=max(1, min(15, len(vs.chunks))),
        value=min(DEFAULT_TOP_K, len(vs.chunks)),
    )

    # Strategy-specific controls
    params: dict[str, Any] = {}
    with st.expander("⚙️ Advanced Pipeline Parameters", expanded=False):
        p1, p2, p3 = st.columns(3)
        with p1:
            st.markdown("**Hybrid (RRF)**")
            params["dense_weight"] = st.slider("Dense weight", 0.0, 1.0, DEFAULT_DENSE_WEIGHT, 0.05)
            st.caption(f"BM25 weight: **{1.0 - params['dense_weight']:.2f}**")
            params["rrf_k"] = st.number_input("RRF constant (k)", 10, 120, DEFAULT_RRF_K, step=5)
        with p2:
            st.markdown("**MMR (Diversity)**")
            params["lambda_mult"] = st.slider(
                "Lambda (1=Relevance, 0=Diversity)", 0.0, 1.0, DEFAULT_MMR_LAMBDA, 0.05
            )
            params["fetch_k"] = st.number_input(
                "Candidate fetch_k", min_value=top_k, max_value=max(top_k, len(vs.chunks)), value=min(20, len(vs.chunks))
            )
        with p3:
            st.markdown("**Multi-Query & Compression**")
            params["num_queries"] = st.slider("Generated queries", 2, 5, 3)
            params["allow_offline_fallback"] = st.checkbox(
                "Multi-Query offline fallback if no Gemini key", value=True
            )
            params["threshold"] = st.slider(
                "Compression relevance threshold", 0.0, 0.8, DEFAULT_COMPRESSION_THRESHOLD, 0.05
            )
            params["fetch_multiplier"] = st.selectbox("Compression over-fetch ×", [2, 3, 4], index=0)
            params["use_llm_compression"] = st.checkbox(
                "Use Gemini LLM for compression",
                value=False,
                disabled=not gemini_ready,
                help="Requires Gemini API key.",
            )

    b1, b2 = st.columns([1.2, 2.5])
    run_btn = b1.button("Execute Retrieval", type="primary", width="stretch")
    generate_ans = b2.checkbox(
        "Also generate grounded answer with Google Gemini (requires API key)",
        value=False,
        disabled=not gemini_ready,
    )

    if run_btn:
        if not query.strip():
            st.warning("Please enter a query before running retrieval.")
        elif not selected_strategies:
            st.warning("Please select at least one retrieval pipeline.")
        else:
            results_map: dict[str, PipelineResponse] = {}
            with st.spinner("Running selected retrieval pipeline(s)..."):
                for skey in selected_strategies:
                    results_map[skey] = execute_strategy(skey, query.strip(), top_k, params)
            st.session_state.last_playground_results = results_map
            st.session_state.last_playground_query = query.strip()
            st.session_state.last_generated_answer = None

            if generate_ans and gemini_ready:
                # Use the first successful strategy's retrieved chunks as grounded context
                primary_resp = next((r for r in results_map.values() if not r.error and r.results), None)
                if primary_resp:
                    with st.spinner(f"Generating grounded answer via Gemini ({DEFAULT_LLM_MODEL})..."):
                        try:
                            ctx_payload = [
                                {
                                    "source": r.source,
                                    "chunk_id": r.chunk_id,
                                    "content": r.content,
                                }
                                for r in primary_resp.results
                            ]
                            ans = generate_grounded_answer(
                                query.strip(), ctx_payload, api_key=get_effective_api_key()
                            )
                            st.session_state.last_generated_answer = {
                                "answer": ans,
                                "pipeline": primary_resp.display_name,
                                "sources": primary_resp.unique_sources,
                            }
                        except Exception as exc:
                            st.error(f"Gemini answer generation failed: {exc}")

    # Render results from session state
    pg_results: dict[str, PipelineResponse] = st.session_state.last_playground_results
    pg_query: str = st.session_state.last_playground_query

    if pg_results:
        # Clearly distinguish GENERATED ANSWER from RETRIEVED CONTENT
        gen_info = st.session_state.last_generated_answer
        if gen_info:
            st.markdown("### Generated Answer (Google Gemini LLM)")
            st.markdown(
                f"""
                <div class="answer-box">
                    <div style="margin-bottom:0.4rem;">
                        <span class="status-pill pill-info">LLM-Generated</span>
                        <small style="color:#475569;margin-left:0.5rem;">
                            Grounded on chunks from <b>{gen_info['pipeline']}</b>
                        </small>
                    </div>
                    <div>{gen_info['answer']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.divider()

        st.markdown(f"### Retrieved Context for: *\"{pg_query}\"*")
        tab_labels = [resp.display_name for resp in pg_results.values()]
        tabs = st.tabs(tab_labels)
        for tab, (skey, resp) in zip(tabs, pg_results.items()):
            with tab:
                if resp.error:
                    st.error(resp.error)
                    continue
                t1, t2, t3, t4 = st.columns(4)
                t1.metric("Chunks Returned", len(resp.results))
                t2.metric("Unique Sources", len(resp.unique_sources))
                t3.metric("Latency", f"{resp.latency_ms:.2f} ms")
                if resp.compressed_ratio is not None:
                    t4.metric("Chars Trimmed", f"{resp.compressed_ratio:.1f}%")
                else:
                    top_s = f"{resp.results[0].score:.4f}" if resp.results else "—"
                    t4.metric("Top Score", top_s)

                if resp.notes:
                    st.caption(resp.notes)

                if resp.generated_queries:
                    st.markdown("**Generated Query Variants:**")
                    chips = "".join(f'<span class="query-chip">{q}</span>' for q in resp.generated_queries)
                    st.markdown(chips, unsafe_allow_html=True)

                show_diff = skey == "compression"
                if show_diff:
                    show_diff = st.toggle(
                        "Compare Original vs. Compressed side by side",
                        value=True,
                        key="toggle_comp_diff",
                    )

                for r in resp.results:
                    render_result_card(r, pg_query, show_compression_diff=show_diff)

                # On-demand Gemini answer button for this specific tab
                if gemini_ready and resp.results:
                    if st.button(
                        f"Generate Answer from {resp.display_name} Context",
                        key=f"gen_btn_{skey}",
                    ):
                        with st.spinner("Calling Google Gemini..."):
                            try:
                                ctx_payload = [
                                    {"source": r.source, "chunk_id": r.chunk_id, "content": r.content}
                                    for r in resp.results
                                ]
                                ans = generate_grounded_answer(
                                    pg_query, ctx_payload, api_key=get_effective_api_key()
                                )
                                st.session_state.last_generated_answer = {
                                    "answer": ans,
                                    "pipeline": resp.display_name,
                                    "sources": resp.unique_sources,
                                }
                                st.rerun()
                            except Exception as exc:
                                st.error(f"Gemini error: {exc}")


# --------------------------------------------------------------------------- #
# PAGE 5: PIPELINE COMPARISON
# --------------------------------------------------------------------------- #
elif selected_page == "Pipeline Comparison":
    st.title("Pipeline Comparison")
    st.caption("Run the exact same query against multiple retrieval strategies on the shared FAISS/BM25 corpus to inspect ranking differences, overlap, and latency.")

    if not vs.is_ready:
        st.warning("No FAISS index is built yet. Upload and index documents first — or load the sample corpus below.")
        if st.button("Load Sample Corpus & Index Now", type="primary"):
            with st.spinner("Indexing sample corpus..."):
                _, msg = load_sample_corpus_and_index()
            st.success(msg)
            st.rerun()
        st.stop()

    cmp_query = st.text_input(
        "Comparison Query",
        value=st.session_state.last_comparison_query or "What is policy POL-114 and how do carry-over leave days expire?",
        placeholder="Enter a query to benchmark across pipelines...",
    )

    c1, c2 = st.columns([2.5, 1])
    cmp_strategies = c1.multiselect(
        "Pipelines to compare",
        options=list(PIPELINE_REGISTRY.keys()),
        default=["dense", "sparse", "hybrid", "mmr", "compression"],
        format_func=lambda k: PIPELINE_REGISTRY[k]["name"],
    )
    cmp_k = c2.slider(
        "Top-K",
        min_value=1,
        max_value=max(1, min(12, len(vs.chunks))),
        value=min(4, len(vs.chunks)),
    )

    col_p1, col_p2, col_p3 = st.columns(3)
    cmp_dense_w = col_p1.slider("Hybrid Dense Weight", 0.0, 1.0, DEFAULT_DENSE_WEIGHT, 0.05)
    cmp_lambda = col_p2.slider("MMR Lambda", 0.0, 1.0, DEFAULT_MMR_LAMBDA, 0.05)
    cmp_allow_fb = col_p3.checkbox("Multi-Query offline fallback", value=True)

    if st.button("Run Side-by-Side Comparison", type="primary"):
        if not cmp_query.strip():
            st.warning("Enter a comparison query.")
        elif len(cmp_strategies) < 2:
            st.warning("Select at least 2 pipelines to compare.")
        else:
            params = {
                "dense_weight": cmp_dense_w,
                "lambda_mult": cmp_lambda,
                "allow_offline_fallback": cmp_allow_fb,
            }
            responses: list[PipelineResponse] = []
            with st.spinner("Executing all selected pipelines..."):
                for skey in cmp_strategies:
                    responses.append(execute_strategy(skey, cmp_query.strip(), cmp_k, params))
            st.session_state.last_comparison_results = responses
            st.session_state.last_comparison_query = cmp_query.strip()

    responses = st.session_state.last_comparison_results
    if responses:
        st.divider()
        st.subheader("Performance Summary")
        summary_df = build_summary_table(responses)
        st.dataframe(summary_df, width="stretch", hide_index=True)

        # Charts row
        ch1, ch2, ch3 = st.columns(3)
        with ch1:
            fig_lat = px.bar(
                summary_df,
                x="Pipeline",
                y="Latency (ms)",
                color="Pipeline",
                title="Execution Latency (ms)",
                template="plotly_white",
            )
            fig_lat.update_layout(height=320, showlegend=False, margin=dict(l=10, r=10, t=42, b=30))
            st.plotly_chart(fig_lat, width="stretch")

        with ch2:
            fig_uniq = px.bar(
                summary_df,
                x="Pipeline",
                y="Unique Docs",
                color="Pipeline",
                title="Unique Source Documents Retrieved",
                template="plotly_white",
            )
            fig_uniq.update_layout(height=320, showlegend=False, margin=dict(l=10, r=10, t=42, b=30))
            st.plotly_chart(fig_uniq, width="stretch")

        with ch3:
            jaccard_df, shared_df = build_overlap_matrix(responses)
            if not jaccard_df.empty:
                fig_hm = go.Figure(
                    data=go.Heatmap(
                        z=jaccard_df.values,
                        x=jaccard_df.columns.tolist(),
                        y=jaccard_df.index.tolist(),
                        text=[[f"{v:.0f}% ({shared_df.iloc[i, j]})" for j, v in enumerate(row)] for i, row in enumerate(jaccard_df.values)],
                        texttemplate="%{text}",
                        colorscale="Indigo" if "indigo" in [c.lower() for c in px.colors.named_colorscales()] else "Blues",
                        zmin=0,
                        zmax=100,
                    )
                )
                fig_hm.update_layout(
                    title="Result Overlap (Jaccard % & Shared)",
                    height=320,
                    margin=dict(l=10, r=10, t=42, b=30),
                )
                st.plotly_chart(fig_hm, width="stretch")

        # Rank agreement table
        st.subheader("Rank Agreement Matrix")
        rank_df = build_rank_matrix(responses)
        if not rank_df.empty:
            st.dataframe(rank_df, width="stretch", hide_index=True)

        # Side-by-side chunk view
        st.subheader("Side-by-Side Retrieved Chunks")
        n_cols = min(len(responses), 3)
        for row_start in range(0, len(responses), n_cols):
            batch = responses[row_start : row_start + n_cols]
            cols = st.columns(len(batch))
            for col, resp in zip(cols, batch):
                with col:
                    st.markdown(f"#### {resp.display_name}")
                    st.caption(f"Latency: **{resp.latency_ms:.2f} ms** · Unique docs: **{len(resp.unique_sources)}**")
                    if resp.error:
                        st.error(resp.error)
                        continue
                    for r in resp.results:
                        snippet = r.content[:260] + ("…" if len(r.content) > 260 else "")
                        st.markdown(
                            f"""
                            <div class="chunk-box">
                                <div style="font-size:0.78rem;color:#475569;margin-bottom:0.25rem;">
                                    <b>#{r.rank}</b> · <code>{r.chunk_id}</code> · {r.source} · <b>{r.score:.4f}</b>
                                </div>
                                <div style="font-size:0.84rem;">{snippet}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )


# --------------------------------------------------------------------------- #
# PAGE 6: EVALUATION DASHBOARD
# --------------------------------------------------------------------------- #
elif selected_page == "Evaluation Dashboard":
    st.title("Evaluation Dashboard")
    st.caption(
        "Compute genuine **Precision@K**, **Recall@K**, **MRR**, **NDCG@K**, **Hit Rate@K**, and **Latency** "
        "against user-defined ground-truth labels. No fake or synthetic scores are ever generated."
    )

    if not vs.is_ready:
        st.warning("Index documents first to define ground-truth relevance labels and run evaluations.")
        st.stop()

    gt_list: list[GroundTruthItem] = st.session_state.ground_truth
    all_chunk_ids = [str(c.metadata.get("chunk_id", "")) for c in vs.chunks]
    all_sources = sorted({str(c.metadata.get("source", "unknown")) for c in vs.chunks})

    # Ground truth builder
    with st.expander("➕ Add Ground-Truth Evaluation Query", expanded=(len(gt_list) == 0)):
        gt_query = st.text_input("Test Query", placeholder="e.g., What is the hotel nightly cap in London?")
        gt_level = st.radio(
            "Ground-Truth Granularity",
            ["chunk", "document"],
            horizontal=True,
            format_func=lambda x: "Chunk-level (`chunk_id`)" if x == "chunk" else "Document-level (`source`)",
        )
        if gt_level == "chunk":
            # Helper preview so users can pick real chunk IDs confidently
            chunk_search = st.text_input("Search chunks to find relevant IDs", placeholder="Filter by text or filename...")
            matching_chunks = [
                c
                for c in vs.chunks
                if not chunk_search.strip()
                or chunk_search.lower() in c.page_content.lower()
                or chunk_search.lower() in str(c.metadata.get("source", "")).lower()
            ]
            label_map = {
                str(c.metadata["chunk_id"]): f"{c.metadata['chunk_id']} ({c.metadata.get('source','')}) — {c.page_content[:75].replace(chr(10),' ')}…"
                for c in matching_chunks
            }
            sel_chunks = st.multiselect(
                "Mark relevant chunk(s)",
                options=list(label_map.keys()),
                format_func=lambda cid: label_map.get(cid, cid),
            )
            sel_sources: list[str] = []
        else:
            sel_sources = st.multiselect("Mark relevant document(s)", options=all_sources)
            sel_chunks = []

        if st.button("Save Ground-Truth Entry", type="primary"):
            if not gt_query.strip():
                st.error("Test query cannot be empty.")
            elif gt_level == "chunk" and not sel_chunks:
                st.error("Select at least one relevant chunk ID.")
            elif gt_level == "document" and not sel_sources:
                st.error("Select at least one relevant source document.")
            else:
                new_id = f"Q{len(gt_list) + 1:02d}"
                item = GroundTruthItem(
                    query_id=new_id,
                    query=gt_query.strip(),
                    relevant_chunk_ids=sel_chunks,
                    relevant_sources=sel_sources,
                    level=gt_level,
                )
                gt_list.append(item)
                save_ground_truth(gt_list)
                st.success(f"Saved ground-truth query `{new_id}`.")
                st.rerun()

    st.divider()
    st.subheader(f"Ground-Truth Benchmark Set ({len(gt_list)} queries)")

    if not gt_list:
        st.info(
            "**Metrics Unavailable:** Precision@K, Recall@K, MRR, and NDCG@K cannot yet be calculated "
            "because no ground-truth relevance labels have been defined for this corpus. "
            "Use the form above (or import a JSON benchmark set below) to add real labeled queries."
        )
    else:
        gt_rows = [
            {
                "ID": item.query_id,
                "Query": item.query,
                "Level": item.level.capitalize(),
                "Relevant Targets": ", ".join(item.relevant_chunk_ids if item.level == "chunk" else item.relevant_sources),
                "Count": len(item.target_set),
            }
            for item in gt_list
        ]
        st.dataframe(pd.DataFrame(gt_rows), width="stretch", hide_index=True)

        ec1, ec2, ec3 = st.columns([1.6, 1, 1])
        with ec1:
            eval_strats = st.multiselect(
                "Pipelines to evaluate",
                options=list(PIPELINE_REGISTRY.keys()),
                default=["dense", "sparse", "hybrid", "mmr", "compression"],
                format_func=lambda k: PIPELINE_REGISTRY[k]["name"],
            )
        with ec2:
            eval_k = st.slider("Evaluation cutoff K", 1, max(1, min(10, len(vs.chunks))), min(DEFAULT_TOP_K, len(vs.chunks)))
        with ec3:
            st.markdown("<div style='height:1.65rem'></div>", unsafe_allow_html=True)
            run_eval = st.button("Run Evaluation Suite", type="primary", width="stretch")

        # Manage / export / import controls
        m_c1, m_c2, m_c3 = st.columns([1.5, 1, 1])
        with m_c1:
            del_id = st.selectbox("Delete query", ["—"] + [i.query_id for i in gt_list], label_visibility="collapsed")
        with m_c2:
            if st.button("Delete Selected", width="stretch", disabled=(del_id == "—")):
                st.session_state.ground_truth = [i for i in gt_list if i.query_id != del_id]
                save_ground_truth(st.session_state.ground_truth)
                st.rerun()
        with m_c3:
            st.download_button(
                "Export JSON",
                data=json.dumps([i.__dict__ for i in gt_list], indent=2),
                file_name="eval_ground_truth.json",
                mime="application/json",
                width="stretch",
            )

        if run_eval:
            if not eval_strats:
                st.warning("Select at least one pipeline to evaluate.")
            else:
                with st.spinner("Evaluating selected pipelines against ground truth..."):
                    summary_df, details_df = run_benchmark_suite(
                        ground_truth_items=gt_list,
                        strategy_keys=eval_strats,
                        runner=lambda sk, q, k: execute_strategy(
                            sk, q, k, {"allow_offline_fallback": True}
                        ),
                        k=eval_k,
                    )
                st.session_state.eval_summary_df = summary_df
                st.session_state.eval_details_df = details_df
                st.session_state.eval_k = eval_k

        # Check stale chunk IDs warning
        stale_targets = [
            cid
            for item in gt_list
            if item.level == "chunk"
            for cid in item.relevant_chunk_ids
            if cid not in set(all_chunk_ids)
        ]
        if stale_targets:
            st.warning(
                f"Some labeled chunk IDs ({', '.join(stale_targets[:5])}) do not exist in the current index "
                "(possibly re-chunked). Update or delete those entries for accurate metrics."
            )

        summary_df = st.session_state.eval_summary_df
        details_df = st.session_state.eval_details_df
        ek = st.session_state.eval_k
        if summary_df is not None and not summary_df.empty:
            st.divider()
            st.subheader(f"Evaluation Results (Cutoff K={ek})")
            st.dataframe(summary_df, width="stretch", hide_index=True)

            metric_cols = [f"Precision@{ek}", f"Recall@{ek}", "MRR", f"NDCG@{ek}"]
            ok_sum = summary_df[summary_df["Status"] == "OK"]
            if not ok_sum.empty:
                melted = ok_sum.melt(
                    id_vars=["Pipeline"],
                    value_vars=metric_cols,
                    var_name="Metric",
                    value_name="Score",
                )
                ch1, ch2 = st.columns([1.8, 1])
                with ch1:
                    fig_m = px.bar(
                        melted,
                        x="Pipeline",
                        y="Score",
                        color="Metric",
                        barmode="group",
                        range_y=[0, 1.05],
                        title=f"IR Metrics Comparison (K={ek})",
                        template="plotly_white",
                    )
                    fig_m.update_layout(height=360, margin=dict(l=20, r=20, t=42, b=30))
                    st.plotly_chart(fig_m, width="stretch")
                with ch2:
                    fig_lat = px.bar(
                        ok_sum,
                        x="Pipeline",
                        y="Avg Latency (ms)",
                        color="Pipeline",
                        title="Average Latency (ms)",
                        template="plotly_white",
                    )
                    fig_lat.update_layout(height=360, showlegend=False, margin=dict(l=20, r=20, t=42, b=30))
                    st.plotly_chart(fig_lat, width="stretch")

            with st.expander("Per-Query Detailed Breakdown"):
                st.dataframe(details_df, width="stretch", hide_index=True)

    # Optional JSON import
    with st.expander("Import Ground-Truth JSON"):
        uploaded_gt = st.file_uploader("Upload eval_ground_truth.json", type=["json"], key="gt_import")
        if uploaded_gt is not None:
            try:
                raw_items = json.loads(uploaded_gt.getvalue().decode("utf-8"))
                parsed = [GroundTruthItem(**it) for it in raw_items if isinstance(it, dict)]
                if st.button("Load Imported Benchmark Set"):
                    st.session_state.ground_truth = parsed
                    save_ground_truth(parsed)
                    st.success(f"Imported {len(parsed)} ground-truth item(s).")
                    st.rerun()
            except Exception as exc:
                st.error(f"Invalid ground-truth JSON: {exc}")


# --------------------------------------------------------------------------- #
# PAGE 7: ABOUT PROJECT
# --------------------------------------------------------------------------- #
elif selected_page == "About Project":
    st.title("About This Project")
    st.markdown(
        """
        ### What is a Data Retrieval Pipeline?
        In a **Retrieval-Augmented Generation (RAG)** system, the retrieval pipeline is responsible for locating
        the most relevant passages from an external knowledge base before handing them to a Large Language Model (LLM).
        Documents are ingested, cleaned, chunked with overlap, and indexed in vector and lexical stores so user queries
        can be answered accurately with traceable citations and fewer hallucinations.
        """
    )

    strategies_info = [
        (
            "1. Dense Vector Retrieval (FAISS)",
            "Encodes chunks and queries into continuous L2-normalized embedding vectors and retrieves nearest neighbors by cosine similarity via FAISS (`IndexFlatIP`).",
            "Captures semantic meaning, paraphrases, and conceptual similarity even without exact word overlap.",
            "Can miss rare identifiers, policy codes (`POL-114`), or acronyms; often returns near-duplicate chunks.",
        ),
        (
            "2. Sparse Retrieval (BM25)",
            "Scores documents using probabilistic lexical matching (`BM25Okapi`) combining term frequency saturation, inverse document frequency, and length normalization.",
            "Extremely fast, requires zero API keys or GPUs, and excels on exact keywords, IDs, part numbers, and technical codes.",
            "Struggles with vocabulary mismatch (e.g., querying 'desk money' when the document says 'home-office stipend').",
        ),
        (
            "3. Hybrid Retrieval (Reciprocal Rank Fusion)",
            "Executes both Dense and BM25 retrieval and merges their ranked lists using weighted Reciprocal Rank Fusion: `score(d) = Σ w_i / (k + rank_i)`.",
            "Combines semantic breadth with exact-match precision; robust because RRF depends on ranks rather than incompatible raw score scales.",
            "Slightly higher latency than a single retriever; tuning dense vs. sparse weight benefits from evaluation data.",
        ),
        (
            "4. MMR (Maximum Marginal Relevance)",
            "Over-fetches candidates from FAISS, then greedily selects chunks maximizing `λ·sim(q, d) − (1−λ)·max sim(d, selected)`.",
            "Reduces redundancy and surfaces complementary information across multi-topic queries.",
            "Aggressive diversity (low λ) may trade away a highly relevant chunk for a less relevant novel one.",
        ),
        (
            "5. Multi-Query Retrieval",
            "Rewrites a user query into multiple diverse alternative formulations (via Google Gemini LLM, or optional offline synonym/keyword expansion), retrieves for each, deduplicates, and fuses via RRF.",
            "Significantly improves recall on vague, underspecified, or differently-phrased questions.",
            "Adds LLM latency and API cost per query; poorly rewritten queries can introduce retrieval drift.",
        ),
        (
            "6. Contextual Compression Retrieval",
            "Retrieves a larger candidate pool first, then filters or extracts only query-relevant sentences (offline extractive filter or optional Gemini LLM extractor).",
            "Reduces prompt token count and noise before passing context to the LLM; directly highlights key facts.",
            "Lossy compression can occasionally drop helpful surrounding context or caveats.",
        ),
    ]

    for title, desc, adv, lim in strategies_info:
        with st.expander(title, expanded=False):
            st.markdown(f"**How it works:** {desc}")
            c1, c2 = st.columns(2)
            c1.success(f"**Advantages:** {adv}")
            c2.warning(f"**Limitations:** {lim}")

    st.markdown("### Strategy Comparison Matrix")
    comp_table = pd.DataFrame(
        [
            {"Strategy": "Dense (FAISS)", "Type": "Semantic", "Key Needed?": "Optional", "Strength": "Paraphrases & concepts", "Key Knob": "Embedding model, Top-K"},
            {"Strategy": "Sparse (BM25)", "Type": "Lexical", "Key Needed?": "No", "Strength": "Exact terms & IDs", "Key Knob": "k1, b, tokenizer"},
            {"Strategy": "Hybrid (RRF)", "Type": "Combined", "Key Needed?": "Optional", "Strength": "Balanced production recall", "Key Knob": "Dense weight, RRF k"},
            {"Strategy": "MMR", "Type": "Diversity", "Key Needed?": "Optional", "Strength": "Non-redundant results", "Key Knob": "Lambda (λ), fetch_k"},
            {"Strategy": "Multi-Query", "Type": "Expansion", "Key Needed?": "Gemini (or fallback)", "Strength": "Ambiguous queries", "Key Knob": "# generated queries"},
            {"Strategy": "Compression", "Type": "Post-Retrieval", "Key Needed?": "No (LLM optional)", "Strength": "Compact LLM context", "Key Knob": "Relevance threshold"},
        ]
    )
    st.dataframe(comp_table, width="stretch", hide_index=True)

    st.markdown(
        """
        ### Technology Stack
        - **Frontend:** Streamlit + Plotly interactive visualizations
        - **RAG Framework:** LangChain Core / Community / Text Splitters
        - **Vector Store:** FAISS (`faiss-cpu`, local persistence)
        - **Sparse Search:** `rank-bm25` (`BM25Okapi`)
        - **Embeddings:** Local Offline TF-IDF + SVD, Google Gemini (`models/gemini-embedding-001`), optional Sentence Transformers
        - **LLM (Optional):** Google Gemini (`gemini-3.5-flash-lite`) via `langchain-google-genai`
        - **Extraction & Data:** PyPDF, python-docx, Pandas, scikit-learn, python-dotenv
        """
    )
