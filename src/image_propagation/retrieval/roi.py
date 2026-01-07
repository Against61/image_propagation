from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List

import numpy as np

from ..config import ROISettings


@dataclass
class ROIBox:
    x0: float
    y0: float
    x1: float
    y1: float
    score: float


@dataclass
class ROIEmbedding:
    box: ROIBox
    embedding: np.ndarray


class ROIExtractor:
    """Selects informative regions from patch-level embeddings."""

    def __init__(self, settings: ROISettings):
        self.settings = settings

    def extract(
        self,
        patch_embeddings: np.ndarray,
        attention_map: np.ndarray | None,
    ) -> List[ROIEmbedding]:
        if self.settings.max_regions <= 0:
            return []
        if patch_embeddings.ndim != 2:
            raise ValueError("Patch embeddings must be shaped (num_patches, hidden_dim)")

        grid_size = int(np.sqrt(patch_embeddings.shape[0]))
        if grid_size * grid_size != patch_embeddings.shape[0]:
            raise ValueError("Patch embeddings count must form a square grid")

        if attention_map is not None:
            rois = self._select_by_attention(attention_map, grid_size)
        else:
            rois = self._select_by_grid(grid_size)

        roi_embeddings: List[ROIEmbedding] = []
        for idx, score in rois:
            row, col = divmod(idx, grid_size)
            patch_size = 1.0 / grid_size
            box = ROIBox(
                x0=col * patch_size,
                y0=row * patch_size,
                x1=(col + 1) * patch_size,
                y1=(row + 1) * patch_size,
                score=score,
            )
            embedding = patch_embeddings[idx]
            roi_embeddings.append(ROIEmbedding(box=box, embedding=embedding))
        return roi_embeddings

    def _select_by_attention(self, attention_map: np.ndarray, grid_size: int):
        flat = attention_map.flatten()
        if flat.shape[0] != grid_size * grid_size:
            raise ValueError("Attention map shape must match patch grid size")
        indices = np.argsort(-flat)
        selected = []
        for idx in indices:
            score = float(flat[idx])
            if score < self.settings.activation_threshold:
                continue
            selected.append((int(idx), score))
            if len(selected) >= self.settings.max_regions:
                break
        if not selected:
            # Fallback to top-K regardless of threshold
            selected = [(int(idx), float(flat[idx])) for idx in indices[: self.settings.max_regions]]
        return selected

    def _select_by_grid(self, grid_size: int):
        if self.settings.max_regions <= 0:
            return []
        step = max(1, grid_size // max(1, int(np.sqrt(self.settings.max_regions))))
        selected = []
        for row in range(0, grid_size, step):
            for col in range(0, grid_size, step):
                idx = row * grid_size + col
                selected.append((idx, 1.0))
                if len(selected) >= self.settings.max_regions:
                    return selected
        return selected


__all__ = ["ROIExtractor", "ROIEmbedding", "ROIBox"]
