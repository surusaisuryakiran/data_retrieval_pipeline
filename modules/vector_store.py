"""Persistent FAISS vector store wrapper with exact cosine similarity and vector access."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from langchain_community.docstore.in_memory import InMemoryDocstore
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from config.settings import (
    INDEX_DIR,
    PROVIDER_OFFLINE_TFIDF,
)
from modules.embedding_manager import (
    LOCAL_EMBEDDER_FILENAME,
    LocalOfflineEmbeddings,
    create_embeddings,
    normalize_vectors,
)

MANIFEST_FILENAME = "manifest.json"
VECTORS_FILENAME = "vectors.npy"
CHUNKS_FILENAME = "chunks.json"


@dataclass
class IndexManifest:
    """Metadata describing the persisted FAISS index."""

    embedding_provider: str
    embedding_model: str
    embedding_dim: int
    chunk_size: int
    chunk_overlap: int
    num_documents: int
    num_chunks: int
    total_chars: int
    documents: list[dict[str, Any]] = field(default_factory=list)
    created_at: str = ""
    corpus_fingerprint: str = ""


class VectorStoreManager:
    """Manages building, searching, persisting, and loading a FAISS index and its chunks."""

    def __init__(self, index_dir: Path = INDEX_DIR) -> None:
        self.index_dir = Path(index_dir)
        self.vectorstore: FAISS | None = None
        self.embeddings: Embeddings | None = None
        self.chunks: list[Document] = []
        self.vectors: np.ndarray | None = None
        self.chunk_id_to_pos: dict[str, int] = {}
        self.manifest: IndexManifest | None = None

    @property
    def is_ready(self) -> bool:
        return (
            self.vectorstore is not None
            and self.embeddings is not None
            and len(self.chunks) > 0
            and self.vectors is not None
        )

    def _rebuild_pos_map(self) -> None:
        self.chunk_id_to_pos = {
            str(doc.metadata.get("chunk_id", f"chunk_{i}")): i
            for i, doc in enumerate(self.chunks)
        }

    def build_index(
        self,
        chunks: list[Document],
        embeddings: Embeddings,
        provider: str,
        model_name: str,
        chunk_size: int,
        chunk_overlap: int,
        doc_summaries: list[dict[str, Any]] | None = None,
        corpus_fingerprint: str = "",
    ) -> IndexManifest:
        """Embed all chunks, construct an exact cosine FAISS IndexFlatIP, and persist locally."""
        if not chunks:
            raise ValueError("Cannot build FAISS index with zero document chunks.")

        texts = [c.page_content for c in chunks]
        if isinstance(embeddings, LocalOfflineEmbeddings) and not embeddings.is_fitted:
            embeddings.fit(texts)

        raw_vectors = np.asarray(embeddings.embed_documents(texts), dtype=np.float32)
        if raw_vectors.ndim != 2 or raw_vectors.shape[0] != len(chunks):
            raise RuntimeError(
                f"Embedding output shape mismatch: expected ({len(chunks)}, D), got {raw_vectors.shape}"
            )

        norm_vecs = normalize_vectors(raw_vectors)
        dim = int(norm_vecs.shape[1])

        # Exact Inner Product on L2-normalized vectors == exact Cosine Similarity
        faiss_index = faiss.IndexFlatIP(dim)
        faiss_index.add(norm_vecs)

        docstore_dict: dict[str, Document] = {}
        index_to_docstore_id: dict[int, str] = {}
        for i, doc in enumerate(chunks):
            doc_id = str(doc.metadata.get("chunk_id", f"chunk_{i}"))
            docstore_dict[doc_id] = doc
            index_to_docstore_id[i] = doc_id

        self.vectorstore = FAISS(
            embedding_function=embeddings,
            index=faiss_index,
            docstore=InMemoryDocstore(docstore_dict),
            index_to_docstore_id=index_to_docstore_id,
            normalize_L2=False,
        )
        self.embeddings = embeddings
        self.chunks = list(chunks)
        self.vectors = norm_vecs
        self._rebuild_pos_map()

        unique_docs = sorted({str(c.metadata.get("source", "unknown")) for c in chunks})
        total_chars = sum(len(c.page_content) for c in chunks)
        self.manifest = IndexManifest(
            embedding_provider=provider,
            embedding_model=model_name,
            embedding_dim=dim,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            num_documents=len(unique_docs),
            num_chunks=len(chunks),
            total_chars=total_chars,
            documents=doc_summaries or [{"source": s} for s in unique_docs],
            created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            corpus_fingerprint=corpus_fingerprint,
        )

        self.save()
        return self.manifest

    def save(self) -> None:
        """Persist FAISS index, vectors, chunks JSON, manifest, and local embedder to disk."""
        if not self.is_ready or self.manifest is None:
            raise RuntimeError("No index loaded to save.")
        self.index_dir.mkdir(parents=True, exist_ok=True)
        assert self.vectorstore is not None and self.vectors is not None

        self.vectorstore.save_local(str(self.index_dir))
        np.save(self.index_dir / VECTORS_FILENAME, self.vectors)

        chunks_payload = [
            {"page_content": c.page_content, "metadata": c.metadata} for c in self.chunks
        ]
        (self.index_dir / CHUNKS_FILENAME).write_text(
            json.dumps(chunks_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        (self.index_dir / MANIFEST_FILENAME).write_text(
            json.dumps(asdict(self.manifest), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        if isinstance(self.embeddings, LocalOfflineEmbeddings):
            self.embeddings.save(self.index_dir)

    def has_persisted_index(self) -> bool:
        """Check whether a valid persisted FAISS index exists on disk."""
        return (
            (self.index_dir / "index.faiss").exists()
            and (self.index_dir / "index.pkl").exists()
            and (self.index_dir / MANIFEST_FILENAME).exists()
            and (self.index_dir / VECTORS_FILENAME).exists()
            and (self.index_dir / CHUNKS_FILENAME).exists()
        )

    def load(self, api_key: str | None = None) -> tuple[bool, str]:
        """Restore a persisted FAISS index from disk. Returns (loaded, message)."""
        if not self.has_persisted_index():
            return False, "No persisted FAISS index found."

        try:
            manifest_data = json.loads(
                (self.index_dir / MANIFEST_FILENAME).read_text(encoding="utf-8")
            )
            manifest = IndexManifest(**manifest_data)

            if manifest.embedding_provider == PROVIDER_OFFLINE_TFIDF:
                embeddings: Embeddings = LocalOfflineEmbeddings.load(self.index_dir)
            else:
                embeddings, _ = create_embeddings(
                    provider=manifest.embedding_provider,
                    model_name=manifest.embedding_model,
                    api_key=api_key,
                )

            vectorstore = FAISS.load_local(
                str(self.index_dir),
                embeddings,
                allow_dangerous_deserialization=True,
            )
            chunks_raw = json.loads(
                (self.index_dir / CHUNKS_FILENAME).read_text(encoding="utf-8")
            )
            chunks = [
                Document(page_content=item["page_content"], metadata=item["metadata"])
                for item in chunks_raw
            ]
            vectors = np.load(self.index_dir / VECTORS_FILENAME)

            self.vectorstore = vectorstore
            self.embeddings = embeddings
            self.chunks = chunks
            self.vectors = np.asarray(vectors, dtype=np.float32)
            self.manifest = manifest
            self._rebuild_pos_map()
            return True, f"Loaded persisted index ({manifest.num_chunks} chunks, {manifest.embedding_model})."
        except Exception as exc:
            return False, f"Could not load persisted index: {exc}"

    def embed_query(self, query: str) -> np.ndarray:
        """Return L2-normalized float32 query embedding vector."""
        if not self.is_ready or self.embeddings is None:
            raise RuntimeError("Vector store is not initialized.")
        q_vec = np.asarray(self.embeddings.embed_query(query), dtype=np.float32)
        return normalize_vectors(q_vec)[0]

    def similarity_search_with_scores(
        self, query: str, k: int = 4
    ) -> list[tuple[Document, float]]:
        """Run exact cosine similarity search via FAISS and return (Document, cosine_score)."""
        if not self.is_ready or self.vectorstore is None:
            raise RuntimeError("Vector store is not initialized.")
        actual_k = min(max(1, k), len(self.chunks))
        q_norm = self.embed_query(query)
        scores, indices = self.vectorstore.index.search(q_norm.reshape(1, -1), actual_k)

        results: list[tuple[Document, float]] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.chunks):
                continue
            doc = self.chunks[int(idx)]
            results.append((doc, float(score)))
        return results

    def get_vectors_for_indices(self, indices: list[int]) -> np.ndarray:
        """Return normalized embedding matrix for the requested chunk indices."""
        if self.vectors is None:
            raise RuntimeError("Vectors are not available.")
        return self.vectors[indices]

    def get_candidate_pool_with_indices(
        self, query: str, fetch_k: int = 20
    ) -> tuple[np.ndarray, list[tuple[int, Document, float]]]:
        """Return (query_vec, [(pos, doc, cosine_score), ...]) for MMR and compression."""
        if not self.is_ready or self.vectorstore is None:
            raise RuntimeError("Vector store is not initialized.")
        actual_k = min(max(1, fetch_k), len(self.chunks))
        q_norm = self.embed_query(query)
        scores, indices = self.vectorstore.index.search(q_norm.reshape(1, -1), actual_k)
        pool: list[tuple[int, Document, float]] = []
        for score, idx in zip(scores[0], indices[0]):
            pos = int(idx)
            if 0 <= pos < len(self.chunks):
                pool.append((pos, self.chunks[pos], float(score)))
        return q_norm, pool

    def clear(self, delete_disk: bool = True) -> None:
        """Reset in-memory state and optionally remove persisted files."""
        self.vectorstore = None
        self.embeddings = None
        self.chunks = []
        self.vectors = None
        self.chunk_id_to_pos = {}
        self.manifest = None
        if delete_disk and self.index_dir.exists():
            for fname in (
                "index.faiss",
                "index.pkl",
                MANIFEST_FILENAME,
                VECTORS_FILENAME,
                CHUNKS_FILENAME,
                LOCAL_EMBEDDER_FILENAME,
            ):
                p = self.index_dir / fname
                if p.exists():
                    p.unlink()
