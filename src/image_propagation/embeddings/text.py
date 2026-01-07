from __future__ import annotations

from typing import Iterable, List

import numpy as np
from sentence_transformers import SentenceTransformer

from ..config import TextEmbedderSettings


class TextEmbedder:
    """Thin wrapper around sentence-transformers for textual attributes."""

    def __init__(self, config: TextEmbedderSettings):
        self.config = config
        self.model = SentenceTransformer(config.model_name, device=config.device)

    def encode(self, texts: Iterable[str]) -> np.ndarray:
        embeddings = self.model.encode(
            list(texts),
            convert_to_numpy=True,
            normalize_embeddings=self.config.normalize,
        )
        return embeddings.astype(np.float32)


__all__ = ["TextEmbedder"]
