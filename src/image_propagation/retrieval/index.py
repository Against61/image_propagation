from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional

import numpy as np

from ..config import IndexSettings


@dataclass
class RetrievalResult:
    id: int
    score: float
    metadata: Dict[str, Any]


class EmbeddingIndex:
    """Thin abstraction over FAISS / numpy-based nearest neighbour search."""

    def __init__(self, settings: IndexSettings):
        self.settings = settings
        self._index = None
        self._metadata: List[Dict[str, Any]] = []
        self._labels: List[int] = []
        self._matrix: Optional[np.ndarray] = None
        self.dimension: Optional[int] = None

    def fit(self, embeddings: np.ndarray, metadata: Iterable[Dict[str, Any]]) -> None:
        if embeddings.ndim != 2:
            raise ValueError("Embeddings must be a 2D array")
        self.dimension = embeddings.shape[1]
        meta_list = list(metadata)
        if len(meta_list) != embeddings.shape[0]:
            raise ValueError("Metadata length must match number of embeddings")

        if self.settings.index_type == "faiss":
            self._build_faiss_index(embeddings)
            self._matrix = None
        else:
            # Keep a copy for brute-force cosine similarity
            self._matrix = embeddings.astype(np.float32)
            self._index = None

        self._metadata = meta_list
        self._labels = list(range(len(meta_list)))

    def search(self, query: np.ndarray, top_k: int = 5) -> List[RetrievalResult]:
        if self.dimension is None:
            raise RuntimeError("Index has not been built. Call fit() first.")
        query = query.reshape(1, -1).astype(np.float32)
        if self.settings.index_type == "faiss":
            distances, indices = self._search_faiss(query, top_k)
        else:
            distances, indices = self._search_numpy(query, top_k)
        return [
            RetrievalResult(
                id=int(self._labels[idx]),
                score=float(score),
                metadata=self._metadata[self._labels[idx]],
            )
            for score, idx in zip(distances[0], indices[0])
        ]

    def _build_faiss_index(self, embeddings: np.ndarray) -> None:
        try:
            import faiss  # type: ignore
        except ImportError as exc:  # pragma: no cover - handled gracefully
            raise RuntimeError(
                "faiss is not installed. Install faiss-cpu or select index_type='sklearn'."
            ) from exc

        embeddings = embeddings.astype(np.float32)
        index = faiss.IndexFlatIP(self.dimension)  # type: ignore[arg-type]
        if self.settings.use_gpu and faiss.get_num_gpus() > 0:
            res = faiss.StandardGpuResources()
            index = faiss.index_cpu_to_gpu(res, 0, index)
        index.add(embeddings)
        self._index = index

    def _search_faiss(self, query: np.ndarray, top_k: int):
        distances, indices = self._index.search(query, top_k)  # type: ignore[union-attr]
        return distances, indices

    def _search_numpy(self, query: np.ndarray, top_k: int):
        if self._matrix is None:
            raise RuntimeError("Numpy index not initialised")
        # Assume embeddings already normalised. Cosine == dot product.
        scores = np.dot(query, self._matrix.T)
        idx = np.argsort(-scores, axis=1)[:, :top_k]
        top_scores = np.take_along_axis(scores, idx, axis=1)
        return top_scores, idx


__all__ = ["EmbeddingIndex", "RetrievalResult"]
