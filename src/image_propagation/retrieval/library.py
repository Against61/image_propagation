from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from ..config import IndexSettings
from .index import EmbeddingIndex, RetrievalResult


@dataclass
class ReferenceItem:
    id: int
    image_path: Path
    global_embedding: np.ndarray
    metadata: Dict[str, Any] = field(default_factory=dict)
    text_embedding: Optional[np.ndarray] = None


class ReferenceLibrary:
    """Stores reference embeddings and exposes retrieval capabilities."""

    def __init__(self, index_settings: IndexSettings):
        self.items: List[ReferenceItem] = []
        self.index = EmbeddingIndex(index_settings)
        self._built = False

    def add_item(self, item: ReferenceItem) -> None:
        self.items.append(item)
        self._built = False

    def build(self) -> None:
        if not self.items:
            raise ValueError("Cannot build index without reference items")
        embeddings = np.stack([item.global_embedding for item in self.items]).astype(
            np.float32
        )
        metadata = [self._build_metadata(item) for item in self.items]
        self.index.fit(embeddings, metadata)
        self._built = True

    def _build_metadata(self, item: ReferenceItem) -> Dict[str, Any]:
        return {
            "id": item.id,
            "path": str(item.image_path),
            "brand": item.metadata.get("brand"),
            "category": item.metadata.get("category"),
            "notes": item.metadata.get("notes"),
            "captions": item.metadata.get("captions"),
        }

    def search(
        self, query_embedding: np.ndarray, top_k: int = 5
    ) -> List[RetrievalResult]:
        if not self._built:
            raise RuntimeError("ReferenceLibrary must be built before search")
        return self.index.search(query_embedding, top_k)

    def get_item(self, item_id: int) -> ReferenceItem:
        return self.items[item_id]


__all__ = ["ReferenceItem", "ReferenceLibrary"]
