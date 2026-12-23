"""Embedding model manager supporting Offline TF-IDF/SVD, Google Gemini, and Sentence Transformers."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
from langchain_core.embeddings import Embeddings
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from config.settings import (
    DEFAULT_GEMINI_EMBEDDING_MODEL,
    DEFAULT_LOCAL_ST_MODEL,
    PROVIDER_GEMINI,
    PROVIDER_OFFLINE_TFIDF,
    PROVIDER_SENTENCE_TRANSFORMERS,
    get_api_key,
)

LOCAL_EMBEDDER_FILENAME = "local_embedder.joblib"


class LocalOfflineEmbeddings(Embeddings):
    """100% offline L2-normalized dense embeddings using TF-IDF (+ optional TruncatedSVD).

    Produces clean unit-norm vectors compatible with FAISS inner-product cosine similarity
    and MMR, requiring zero API keys or large model downloads.
    """

    def __init__(self, max_features: int = 4096, n_components: int = 256) -> None:
        self.max_features = max_features
        self.n_components = n_components
        self.vectorizer: TfidfVectorizer | None = None
        self.svd: TruncatedSVD | None = None
        self.dimension: int = 0
        self._fitted = False

    @property
    def is_fitted(self) -> bool:
        return self._fitted

    def fit(self, texts: list[str]) -> "LocalOfflineEmbeddings":
        """Fit vectorizer (and optional LSA/SVD projection) on the indexed corpus."""
        clean = [t if t and t.strip() else "empty" for t in texts]
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            sublinear_tf=True,
            ngram_range=(1, 2),
            max_features=self.max_features,
            token_pattern=r"(?u)\b[a-zA-Z0-9]+(?:[-_][a-zA-Z0-9]+)*\b",
        )
        matrix = self.vectorizer.fit_transform(clean)
        n_samples, n_features = matrix.shape

        # Use SVD only when corpus is large enough to benefit meaningfully
        target_dim = min(self.n_components, n_samples - 1, n_features - 1)
        if target_dim >= 8 and n_features > target_dim:
            self.svd = TruncatedSVD(n_components=target_dim, random_state=42)
            dense = self.svd.fit_transform(matrix)
            self.dimension = dense.shape[1]
        else:
            self.svd = None
            self.dimension = n_features

        self._fitted = True
        return self

    def _transform(self, texts: list[str]) -> np.ndarray:
        if not self._fitted or self.vectorizer is None:
            self.fit(texts)
        assert self.vectorizer is not None
        clean = [t if t and t.strip() else "empty" for t in texts]
        matrix = self.vectorizer.transform(clean)
        if self.svd is not None:
            dense = self.svd.transform(matrix)
        else:
            dense = matrix.toarray()
        dense = np.asarray(dense, dtype=np.float32)
        if dense.shape[1] == 0:
            return np.zeros((len(clean), 1), dtype=np.float32)
        norms = np.linalg.norm(dense, axis=1, keepdims=True)
        # Avoid NaN for out-of-vocabulary queries
        safe = np.where(norms > 1e-12, dense / np.where(norms > 1e-12, norms, 1.0), 0.0)
        return np.asarray(safe, dtype=np.float32)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        if not self._fitted:
            self.fit(texts)
        arr = self._transform(texts)
        return arr.tolist()

    def embed_query(self, text: str) -> list[float]:
        if not self._fitted:
            raise RuntimeError("LocalOfflineEmbeddings must be fitted on a corpus before embedding queries.")
        return self._transform([text])[0].tolist()

    def save(self, directory: Path) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / LOCAL_EMBEDDER_FILENAME
        joblib.dump(
            {
                "max_features": self.max_features,
                "n_components": self.n_components,
                "vectorizer": self.vectorizer,
                "svd": self.svd,
                "dimension": self.dimension,
            },
            path,
        )
        return path

    @classmethod
    def load(cls, directory: Path) -> "LocalOfflineEmbeddings":
        path = directory / LOCAL_EMBEDDER_FILENAME
        if not path.exists():
            raise FileNotFoundError(f"Saved local embedder not found at {path}")
        payload = joblib.load(path)
        inst = cls(
            max_features=payload["max_features"],
            n_components=payload["n_components"],
        )
        inst.vectorizer = payload["vectorizer"]
        inst.svd = payload["svd"]
        inst.dimension = payload["dimension"]
        inst._fitted = True
        return inst


class SentenceTransformerLocalEmbeddings(Embeddings):
    """Optional wrapper around sentence-transformers for local neural embeddings."""

    def __init__(self, model_name: str = DEFAULT_LOCAL_ST_MODEL) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "sentence-transformers is not installed. Install it optionally with: "
                "pip install sentence-transformers"
            ) from exc
        self.model_name = model_name
        self._model = SentenceTransformer(model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vecs = self._model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vecs, dtype=np.float32).tolist()

    def embed_query(self, text: str) -> list[float]:
        vec = self._model.encode([text], normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vec[0], dtype=np.float32).tolist()


def is_sentence_transformers_available() -> bool:
    """Return True if sentence_transformers can be imported."""
    try:
        import sentence_transformers  # noqa: F401
        return True
    except ImportError:
        return False


def create_embeddings(
    provider: str = PROVIDER_OFFLINE_TFIDF,
    model_name: str | None = None,
    api_key: str | None = None,
    corpus_texts: list[str] | None = None,
) -> tuple[Embeddings, str]:
    """Create an Embeddings instance and return (embeddings_object, resolved_model_name)."""
    if provider == PROVIDER_OFFLINE_TFIDF:
        embedder = LocalOfflineEmbeddings()
        if corpus_texts:
            embedder.fit(corpus_texts)
        return embedder, "tfidf-svd-256"

    if provider == PROVIDER_GEMINI:
        resolved_key = get_api_key(api_key)
        if not resolved_key:
            raise ValueError(
                "Google Gemini API key is required for Gemini embeddings. "
                "Set GOOGLE_API_KEY in .env or switch to Local Offline embeddings."
            )
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        chosen = model_name or DEFAULT_GEMINI_EMBEDDING_MODEL
        return (
            GoogleGenerativeAIEmbeddings(model=chosen, google_api_key=resolved_key),
            chosen,
        )

    if provider == PROVIDER_SENTENCE_TRANSFORMERS:
        chosen = model_name or DEFAULT_LOCAL_ST_MODEL
        return SentenceTransformerLocalEmbeddings(model_name=chosen), chosen

    raise ValueError(f"Unknown embedding provider: '{provider}'")


def normalize_vectors(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize a 2D array safely without introducing NaNs."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe = np.where(norms > 1e-12, arr / np.where(norms > 1e-12, norms, 1.0), 0.0)
    return np.asarray(safe, dtype=np.float32)


def cosine_sim_matrix(query_vec: np.ndarray, doc_vecs: np.ndarray) -> np.ndarray:
    """Compute exact cosine similarity between a query vector and a matrix of doc vectors."""
    q = normalize_vectors(query_vec)[0]
    d = normalize_vectors(doc_vecs)
    return np.dot(d, q)
