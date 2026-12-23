"""Contextual Compression Retrieval with extractive offline mode and optional Gemini LLM mode."""
from __future__ import annotations

import time

import numpy as np

from config.settings import DEFAULT_COMPRESSION_THRESHOLD
from modules.vector_store import VectorStoreManager
from retrieval.base import PipelineResponse, RetrievalResult
from retrieval.dense_retriever import DenseRetrieverPipeline
from utils.gemini_client import extract_relevant_sentences_llm, is_gemini_configured
from utils.helpers import split_sentences, tokenize_text


def _compress_extractive(
    query: str,
    text: str,
    vector_store: VectorStoreManager,
    threshold: float,
) -> tuple[str, int, int, float]:
    """Filter passage sentences by combined lexical overlap and embedding cosine similarity."""
    sentences = split_sentences(text)
    if not sentences:
        return text, 0, 0, 0.0
    if len(sentences) == 1:
        return sentences[0], 1, 1, 1.0

    q_terms = set(tokenize_text(query, remove_stopwords=True))
    q_vec = vector_store.embed_query(query)
    assert vector_store.embeddings is not None
    sent_vecs = np.asarray(vector_store.embeddings.embed_documents(sentences), dtype=np.float32)
    norms = np.linalg.norm(sent_vecs, axis=1, keepdims=True)
    sent_vecs = np.where(norms > 1e-12, sent_vecs / np.where(norms > 1e-12, norms, 1.0), 0.0)
    cos_sims = np.dot(sent_vecs, q_vec)

    scored: list[tuple[int, str, float]] = []
    for idx, sent in enumerate(sentences):
        s_terms = set(tokenize_text(sent, remove_stopwords=True))
        lexical = len(q_terms & s_terms) / max(1, len(q_terms)) if q_terms else 0.0
        sem = max(0.0, float(cos_sims[idx]))
        combined = 0.55 * sem + 0.45 * lexical
        scored.append((idx, sent, combined))

    kept = [item for item in scored if item[2] >= threshold]
    if not kept:
        # Fallback: preserve the single highest-scoring sentence so compression isn't blank
        best = max(scored, key=lambda x: x[2])
        kept = [best]

    kept_sorted = sorted(kept, key=lambda x: x[0])
    compressed_text = "\n".join(item[1] for item in kept_sorted)
    avg_score = sum(item[2] for item in kept_sorted) / len(kept_sorted)
    return compressed_text, len(kept_sorted), len(sentences), round(float(avg_score), 4)


class ContextualCompressionRetrieverPipeline:
    """Over-fetches chunks via Dense retrieval and compresses them to query-relevant excerpts."""

    strategy_key = "compression"
    display_name = "Contextual Compression"

    def __init__(
        self,
        vector_store: VectorStoreManager,
        dense_retriever: DenseRetrieverPipeline,
    ) -> None:
        self.vector_store = vector_store
        self.dense_retriever = dense_retriever

    def retrieve(
        self,
        query: str,
        top_k: int = 4,
        initial_fetch_multiplier: int = 2,
        threshold: float = DEFAULT_COMPRESSION_THRESHOLD,
        use_llm: bool = False,
        api_key: str | None = None,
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
                query=query.strip(),
                error="FAISS vector store is not indexed yet. Upload and index documents first.",
            )

        start = time.perf_counter()
        orig_query = query.strip()
        n_total = len(self.vector_store.chunks)
        fetch_k = min(max(top_k, top_k * initial_fetch_multiplier), n_total)

        llm_active = bool(use_llm and is_gemini_configured(api_key))
        mode_label = "Gemini LLM Extractor" if llm_active else "Extractive Sentence Filter (Offline)"
        mode_note = ""
        if use_llm and not is_gemini_configured(api_key):
            mode_note = "Gemini API key missing — used offline extractive compression instead. "

        try:
            initial_resp = self.dense_retriever.retrieve(orig_query, top_k=fetch_k)
            if initial_resp.error:
                return PipelineResponse(
                    strategy=self.strategy_key,
                    display_name=self.display_name,
                    query=orig_query,
                    latency_ms=round((time.perf_counter() - start) * 1000.0, 2),
                    error=initial_resp.error,
                )

            compressed_items: list[RetrievalResult] = []
            total_orig_chars = 0
            total_comp_chars = 0

            for cand in initial_resp.results:
                original_text = cand.content
                total_orig_chars += len(original_text)
                kept_sents = 0
                total_sents = max(1, len(split_sentences(original_text)))
                rel_score = cand.score

                if llm_active:
                    try:
                        extracted = extract_relevant_sentences_llm(
                            orig_query, original_text, api_key=api_key
                        )
                    except Exception:
                        extracted, kept_sents, total_sents, rel_score = _compress_extractive(
                            orig_query, original_text, self.vector_store, threshold
                        )
                    else:
                        if not extracted:
                            continue
                        kept_sents = len(split_sentences(extracted))
                else:
                    extracted, kept_sents, total_sents, rel_score = _compress_extractive(
                        orig_query, original_text, self.vector_store, threshold
                    )

                total_comp_chars += len(extracted)
                reduction_pct = (
                    (1.0 - len(extracted) / len(original_text)) * 100.0
                    if len(original_text) > 0
                    else 0.0
                )
                compressed_items.append(
                    RetrievalResult(
                        rank=0,  # assigned after sorting
                        chunk_id=cand.chunk_id,
                        content=extracted,
                        original_content=original_text,
                        score=round(float(cand.score), 4),
                        score_label="Initial Cosine",
                        source=cand.source,
                        metadata=dict(cand.metadata),
                        extra={
                            "compression_mode": mode_label,
                            "kept_sentences": kept_sents,
                            "total_sentences": total_sents,
                            "orig_chars": len(original_text),
                            "compressed_chars": len(extracted),
                            "reduction_pct": round(max(0.0, reduction_pct), 1),
                            "sentence_relevance": round(float(rel_score), 4),
                            "threshold": threshold,
                        },
                    )
                )

            # Re-rank by initial cosine boosted slightly by sentence relevance, then trim to top_k
            compressed_items.sort(
                key=lambda r: (0.6 * r.score + 0.4 * float(r.extra.get("sentence_relevance", 0.0))),
                reverse=True,
            )
            final_results = compressed_items[: min(max(1, top_k), len(compressed_items))]
            for rank, item in enumerate(final_results, start=1):
                item.rank = rank

            # Compute ratio on returned top-k results vs their original chunks
            ret_orig = sum(int(r.extra.get("orig_chars", 0)) for r in final_results)
            ret_comp = sum(int(r.extra.get("compressed_chars", 0)) for r in final_results)
            ratio = round((1.0 - ret_comp / ret_orig) * 100.0, 1) if ret_orig > 0 else 0.0

            elapsed = (time.perf_counter() - start) * 1000.0
            note = (
                f"{mode_note}Mode: {mode_label}. Over-fetched {len(initial_resp.results)} chunks, "
                f"returned {len(final_results)} compressed result(s) ({ratio:.1f}% characters trimmed)."
            )
            return PipelineResponse(
                strategy=self.strategy_key,
                display_name=self.display_name,
                query=orig_query,
                results=final_results,
                latency_ms=round(elapsed, 2),
                notes=note,
                compressed_ratio=max(0.0, ratio),
            )
        except Exception as exc:
            elapsed = (time.perf_counter() - start) * 1000.0
            return PipelineResponse(
                strategy=self.strategy_key,
                display_name=self.display_name,
                query=orig_query,
                latency_ms=round(elapsed, 2),
                error=f"Contextual compression failed: {exc}",
            )
