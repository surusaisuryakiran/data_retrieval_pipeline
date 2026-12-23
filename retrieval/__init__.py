"""Modular retrieval strategies for comparative RAG evaluation."""
from retrieval.base import PipelineResponse, RetrievalResult
from retrieval.contextual_compression import ContextualCompressionRetrieverPipeline
from retrieval.dense_retriever import DenseRetrieverPipeline
from retrieval.hybrid_retriever import HybridRetrieverPipeline
from retrieval.mmr_retriever import MMRRetrieverPipeline
from retrieval.multi_query_retriever import MultiQueryRetrieverPipeline
from retrieval.sparse_retriever import SparseRetrieverPipeline

PIPELINE_REGISTRY = {
    "dense": {
        "name": "Dense Vector Retrieval",
        "short_name": "Dense (FAISS)",
        "category": "Semantic",
        "requires_gemini": False,
        "description": "Cosine similarity search over L2-normalized embeddings stored in FAISS.",
    },
    "sparse": {
        "name": "Sparse Retrieval (BM25)",
        "short_name": "Sparse (BM25)",
        "category": "Lexical",
        "requires_gemini": False,
        "description": "Exact keyword and term-frequency matching using BM25Okapi.",
    },
    "hybrid": {
        "name": "Hybrid Retrieval (RRF)",
        "short_name": "Hybrid (RRF)",
        "category": "Combined",
        "requires_gemini": False,
        "description": "Combines Dense and BM25 rankings using Reciprocal Rank Fusion.",
    },
    "mmr": {
        "name": "MMR Retrieval",
        "short_name": "MMR",
        "category": "Diversity",
        "requires_gemini": False,
        "description": "Balances query relevance with inter-chunk diversity via lambda tuning.",
    },
    "multi_query": {
        "name": "Multi-Query Retrieval",
        "short_name": "Multi-Query",
        "category": "Query Expansion",
        "requires_gemini": True,
        "description": "Generates alternative queries (Gemini LLM or optional offline fallback) and fuses results.",
    },
    "compression": {
        "name": "Contextual Compression",
        "short_name": "Compression",
        "category": "Post-Retrieval",
        "requires_gemini": False,
        "description": "Over-fetches chunks and compresses them to retain only query-relevant sentences.",
    },
}

__all__ = [
    "PIPELINE_REGISTRY",
    "PipelineResponse",
    "RetrievalResult",
    "DenseRetrieverPipeline",
    "SparseRetrieverPipeline",
    "HybridRetrieverPipeline",
    "MMRRetrieverPipeline",
    "MultiQueryRetrieverPipeline",
    "ContextualCompressionRetrieverPipeline",
]
