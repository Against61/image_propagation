from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List

import numpy as np
from PIL import Image

try:
    from segment_anything import SamAutomaticMaskGenerator, sam_model_registry
except ImportError:  # pragma: no cover - optional dependency
    SamAutomaticMaskGenerator = None  # type: ignore
    sam_model_registry = None  # type: ignore

from skimage.segmentation import slic

from ..config import SegmentationSettings


@dataclass
class Segment:
    mask: np.ndarray
    score: float


class Segmenter:
    """Produces segmentation masks using SAM when available, otherwise SLIC."""

    def __init__(self, settings: SegmentationSettings):
        self.settings = settings
        self.logger = logging.getLogger(__name__)
        self._sam_generator = None
        if settings.enabled and settings.method == "sam":
            self._initialise_sam()

    def _initialise_sam(self) -> None:
        if SamAutomaticMaskGenerator is None:
            self.logger.warning("segment-anything is not installed. Falling back to SLIC segmentation.")
            return
        checkpoint = self.settings.sam_checkpoint
        if checkpoint is None or not Path(checkpoint).exists():
            self.logger.warning(
                "SAM checkpoint not provided or missing (%s). Falling back to SLIC segmentation.",
                checkpoint,
            )
            return
        model_type = self.settings.sam_model
        if sam_model_registry is None or model_type not in sam_model_registry:
            self.logger.warning("Unsupported SAM model '%s'. Falling back to SLIC segmentation.", model_type)
            return
        sam = sam_model_registry[model_type](checkpoint=str(checkpoint))
        sam.to(self.settings.device)
        self._sam_generator = SamAutomaticMaskGenerator(
            model=sam,
            points_per_side=self.settings.points_per_side,
            pred_iou_thresh=self.settings.pred_iou_thresh,
            stability_score_thresh=self.settings.stability_score_thresh,
        )

    def segment(self, image: Image.Image) -> List[Segment]:
        if not self.settings.enabled:
            return []
        if self._sam_generator is not None:
            return self._segment_with_sam(image)
        return self._segment_with_slic(image)

    def _segment_with_sam(self, image: Image.Image) -> List[Segment]:
        assert self._sam_generator is not None
        np_image = np.asarray(image.convert("RGB"))
        masks = self._sam_generator.generate(np_image)
        segments: List[Segment] = []
        for mask in masks:
            seg = mask.get("segmentation")
            if seg is None:
                continue
            segments.append(Segment(mask=seg.astype(bool), score=float(mask.get("score", 0.0))))
            if len(segments) >= self.settings.max_segments:
                break
        return segments

    def _segment_with_slic(self, image: Image.Image) -> List[Segment]:
        np_image = np.asarray(image.convert("RGB"))
        segments = slic(np_image, n_segments=self.settings.slic_segments, start_label=0)
        unique_labels, counts = np.unique(segments, return_counts=True)
        order = np.argsort(-counts)
        masks: List[Segment] = []
        for label in unique_labels[order][: self.settings.max_segments]:
            mask = segments == label
            if mask.sum() == 0:
                continue
            score = float(mask.sum() / segments.size)
            masks.append(Segment(mask=mask, score=score))
        return masks


__all__ = ["Segment", "Segmenter"]
