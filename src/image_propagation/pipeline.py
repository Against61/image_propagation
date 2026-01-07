from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from .config import ImageEmbedderSettings, PipelineSettings
from .embeddings.base import EmbeddingOutput, build_image_embedder
from .embeddings.clip_text import CLIPTextEncoder
from .embeddings.siglip import SiglipTextEncoder
from .embeddings.text import TextEmbedder
from .embeddings.vlm import VisionLanguageAnnotator
from .retrieval.library import ReferenceItem, ReferenceLibrary
from .retrieval.scoring import (
    AuthenticityScorer,
    AuthenticityVerdict,
    SegmentAnalysis,
    SegmentMatch,
)
from .segmentation.sam import Segmenter
from .utils.image import load_image


@dataclass
class SegmentDescriptor:
    mask: np.ndarray
    visual_embedding: Optional[np.ndarray]
    clip_embedding: Optional[np.ndarray]
    detail_text: Optional[str] = None
    detail_score: float = 0.0
    detail_index: Optional[int] = None


@dataclass
class ImageDetail:
    text: str
    embedding: np.ndarray
    segment_index: Optional[int] = None
    assignment_score: float = 0.0


class AuthenticityPipeline:
    """End-to-end pipeline orchestrating embedding extraction and scoring."""

    def __init__(self, config: PipelineSettings | None = None):
        self.config = config or PipelineSettings()
        self.embedder = build_image_embedder(self.config.embeddings)
        self.segmenter = Segmenter(self.config.segmentation)
        self.library = ReferenceLibrary(self.config.index)
        self.metadata_table = self._load_metadata_table()
        self.scorer = AuthenticityScorer(self.config.scoring, self.library)

        self.text_embedder: Optional[TextEmbedder] = None
        if self.config.text_embeddings.enabled:
            try:
                self.text_embedder = TextEmbedder(self.config.text_embeddings)
            except Exception as exc:  # noqa: BLE001
                logging.getLogger(__name__).warning("Text embedder disabled: %s", exc)

        self.vlm: Optional[VisionLanguageAnnotator] = None
        if self.config.vlm.enabled:
            try:
                self.vlm = VisionLanguageAnnotator(self.config.vlm)
            except Exception as exc:  # noqa: BLE001
                logging.getLogger(__name__).warning("VLM disabled: %s", exc)

        self.segment_clip_embedder = None
        self.segment_text_encoder = None
        seg_desc_cfg = self.config.segment_descriptors
        if seg_desc_cfg.clip_model_name:
            try:
                if seg_desc_cfg.clip_model_type == "siglip":
                    clip_settings = ImageEmbedderSettings(
                        model_type="siglip",
                        model_name=seg_desc_cfg.clip_model_name,
                        device=seg_desc_cfg.device,
                        normalize=seg_desc_cfg.normalize,
                    )
                    self.segment_clip_embedder = build_image_embedder(clip_settings)
                    self.segment_text_encoder = SiglipTextEncoder(seg_desc_cfg)
                else:
                    clip_settings = ImageEmbedderSettings(
                        model_type="vit_clip",
                        model_name=seg_desc_cfg.clip_model_name,
                        device=seg_desc_cfg.device,
                        normalize=seg_desc_cfg.normalize,
                    )
                    self.segment_clip_embedder = build_image_embedder(clip_settings)
                    self.segment_text_encoder = CLIPTextEncoder(seg_desc_cfg)
            except Exception as exc:  # noqa: BLE001
                logging.getLogger(__name__).warning(
                    "Segment CLIP encoder disabled: %s", exc
                )

    # ------------------------------------------------------------------
    # Data preparation
    # ------------------------------------------------------------------
    def _load_metadata_table(self) -> Dict[str, Dict[str, Any]]:
        metadata_path = self.config.dataset.metadata_path
        if metadata_path is None or not metadata_path.exists():
            return {}
        suffix = metadata_path.suffix.lower()
        if suffix == ".json":
            import json

            with open(metadata_path, "r", encoding="utf-8") as fp:
                records = json.load(fp)
        elif suffix == ".jsonl":
            import json

            records = []
            with open(metadata_path, "r", encoding="utf-8") as fp:
                for line in fp:
                    if line.strip():
                        records.append(json.loads(line))
        elif suffix == ".csv":
            import csv

            with open(metadata_path, "r", encoding="utf-8") as fp:
                reader = csv.DictReader(fp)
                records = list(reader)
        else:
            raise ValueError(f"Unsupported metadata extension: {suffix}")

        table: Dict[str, Dict[str, Any]] = {}
        for row in records:
            key = row.get("image") or row.get("filename")
            if not key:
                continue
            table[key] = {k: v for k, v in row.items() if k != "image"}
        return table

    def prepare_reference_library(self, force_rebuild: bool = False) -> None:
        if self.library.items and not force_rebuild:
            return

        reference_root = self.config.dataset.reference_root
        if not reference_root.exists():
            raise FileNotFoundError(
                f"Reference directory '{reference_root}' does not exist. Add genuine images first."
            )

        image_paths = sorted(
            [
                p
                for p in reference_root.rglob("*")
                if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
            ]
        )
        if not image_paths:
            raise ValueError("Reference directory does not contain any images")

        self.library.items.clear()
        for idx, image_path in enumerate(image_paths):
            metadata = dict(self._lookup_metadata(image_path))
            raw_image = load_image(image_path)
            image = self._preprocess_image(raw_image)
            embedding = self.embedder.embed(image)
            embedding_np = embedding.to_numpy()
            global_vector = (
                embedding_np.global_embedding.squeeze()
                if embedding_np.global_embedding.ndim > 1
                else embedding_np.global_embedding
            )
            captions = self._describe_image(image)
            if captions:
                metadata["captions"] = captions
                metadata["caption"] = ", ".join(captions)
            detail_texts = self._collect_detail_texts(captions)
            detail_texts = self._normalize_detail_texts(detail_texts)
            if detail_texts:
                metadata["details"] = detail_texts
            text_embedding = self._embed_metadata_text(metadata)
            item = ReferenceItem(
                id=idx,
                image_path=image_path,
                global_embedding=global_vector.astype(np.float32),
                metadata=metadata,
                text_embedding=text_embedding,
            )
            self.library.add_item(item)
            self.metadata_table[image_path.name] = metadata
        self.library.build()

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------
    def score_image(
        self,
        image_path: str | Path,
        query_metadata: Optional[Dict[str, Any]] = None,
        top_k: int = 5,
    ) -> AuthenticityVerdict:
        if not self.library.items:
            raise RuntimeError(
                "Reference library is empty. Call prepare_reference_library() first."
            )

        raw_image = load_image(image_path)
        image = self._preprocess_image(raw_image)
        embedding = self.embedder.embed(image)
        embedding_np = embedding.to_numpy()
        query_global = (
            embedding_np.global_embedding.squeeze()
            if embedding_np.global_embedding.ndim > 1
            else embedding_np.global_embedding
        )

        metadata = dict(query_metadata or {})
        captions = self._describe_image(image)
        if captions:
            metadata.setdefault("captions", captions)
            metadata.setdefault("caption", ", ".join(captions))
        detail_texts = self._collect_detail_texts(captions)
        detail_texts = self._normalize_detail_texts(detail_texts)
        if detail_texts:
            metadata.setdefault("details", detail_texts)
        query_text_embedding = self._embed_metadata_text(metadata)

        retrieved = self.library.search(query_global.astype(np.float32), top_k=top_k)
        if not retrieved:
            raise RuntimeError("No retrieval results returned; cannot score query.")

        top_reference = self.library.get_item(retrieved[0].id)
        reference_image = self._preprocess_image(load_image(top_reference.image_path))
        reference_embedding = self.embedder.embed(reference_image)

        query_masks = self._segment_image(image)
        reference_masks = self._segment_image(reference_image)
        query_segments = self._build_segment_descriptors(
            image, embedding, query_masks
        )
        reference_segments = self._build_segment_descriptors(
            reference_image, reference_embedding, reference_masks
        )
        query_details = self._encode_details(detail_texts)
        self._assign_details_to_segments(query_details, query_segments)

        reference_captions = self._describe_image(reference_image)
        reference_detail_texts = self._collect_detail_texts(reference_captions)
        reference_detail_texts = self._normalize_detail_texts(reference_detail_texts)
        reference_details = self._encode_details(reference_detail_texts)
        self._assign_details_to_segments(reference_details, reference_segments)
        segment_analysis = self._analyze_segments(
            query_segments,
            query_details,
            reference_segments,
            reference_details,
        )

        verdict = self.scorer.score(
            query_global,
            retrieved,
            metadata,
            query_text_embedding,
            detail_texts,
            reference_descriptors=reference_detail_texts,
            segment_analysis=segment_analysis,
        )
        verdict.query_image = np.asarray(image.convert("RGB"))
        verdict.reference_image = np.asarray(reference_image.convert("RGB"))
        verdict.reference_descriptors = reference_detail_texts or verdict.reference_descriptors
        return verdict

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _preprocess_image(self, image: Image.Image) -> Image.Image:
        if not self.config.preprocessing.remove_background:
            return image
        return self._remove_background(image)

    def _remove_background(self, image: Image.Image) -> Image.Image:
        if self.segmenter is None:
            return image
        segments = self.segmenter.segment(image)
        if not segments:
            return image
        mask = np.zeros_like(segments[0].mask, dtype=bool)
        for seg in segments[: self.config.segmentation.max_segments]:
            mask |= np.asarray(seg.mask, dtype=bool)
        if not mask.any():
            return image
        background_value = (
            255 if self.config.preprocessing.background_color == "white" else 0
        )
        background = np.array(
            [background_value, background_value, background_value], dtype=np.uint8
        )
        array = np.array(image.convert("RGB"), dtype=np.uint8, copy=True)
        array[~mask] = background
        return Image.fromarray(array)

    def _segment_image(self, image: Image.Image) -> List[np.ndarray]:
        if self.segmenter is None:
            return []
        segments = self.segmenter.segment(image)
        return [
            np.asarray(seg.mask, dtype=bool)
            for seg in segments[: self.config.segmentation.max_segments]
        ]

    def _build_segment_descriptors(
        self,
        image: Image.Image,
        embedding: EmbeddingOutput,
        segment_masks: List[np.ndarray],
    ) -> List[SegmentDescriptor]:
        if not segment_masks:
            return []

        seg_cfg = self.config.segment_descriptors
        width, height = image.size
        min_pixels = int(width * height * seg_cfg.min_area_ratio)

        patch_embeddings = embedding.patch_embeddings
        patch_grid = None
        grid_size: Optional[int] = None
        if patch_embeddings is not None:
            patches = np.asarray(patch_embeddings, dtype=np.float32)
            if patches.ndim == 2:
                patch_count, hidden_dim = patches.shape
                size = int(np.sqrt(patch_count))
                if size * size == patch_count:
                    patch_grid = patches.reshape(size, size, hidden_dim)
                    grid_size = size

        descriptors: List[SegmentDescriptor] = []
        for mask in segment_masks:
            mask_bool = np.asarray(mask, dtype=bool)
            area = int(mask_bool.sum())
            if area == 0:
                continue
            if min_pixels > 0 and area < min_pixels:
                continue

            clip_crop = self._render_segment_crop(image, mask_bool)

            visual_embedding: Optional[np.ndarray] = None
            if patch_grid is not None and grid_size is not None:
                resized = Image.fromarray(mask_bool.astype(np.uint8)).resize(
                    (grid_size, grid_size), resample=Image.NEAREST
                )
                weights = np.asarray(resized, dtype=np.float32)
                if weights.sum() > 0:
                    weights /= weights.sum()
                    vector = np.tensordot(weights, patch_grid, axes=([0, 1], [0, 1]))
                    norm = np.linalg.norm(vector)
                    if norm > 0:
                        visual_embedding = (vector / norm).astype(np.float32)

            clip_embedding = None
            if clip_crop is not None and self.segment_clip_embedder is not None:
                try:
                    clip_output = self.segment_clip_embedder.embed(clip_crop)
                    clip_np = clip_output.to_numpy().global_embedding
                    clip_embedding = (
                        clip_np.squeeze().astype(np.float32)
                        if clip_np.ndim > 1
                        else clip_np.astype(np.float32)
                    )
                except Exception as exc:  # noqa: BLE001
                    logging.getLogger(__name__).warning(
                        "Segment CLIP embedding failed: %s", exc
                    )

            descriptors.append(
                SegmentDescriptor(
                    mask=mask_bool,
                    visual_embedding=visual_embedding,
                    clip_embedding=clip_embedding,
                )
            )
        return descriptors

    def _collect_detail_texts(self, captions: List[str]) -> List[str]:
        if not captions:
            return []
        details: List[str] = []
        seen: set[str] = set()
        for caption in captions:
            for token in self._extract_tokens(caption):
                if token not in seen:
                    details.append(token)
                    seen.add(token)
        return details

    def _normalize_detail_texts(self, details: List[str]) -> List[str]:
        if not details:
            return details
        if self.vlm is None:
            return details
        if not getattr(self.config.vlm, "detail_normalization_enabled", False):
            return details
        try:
            normalized = self.vlm.canonicalize_details(details)
        except Exception as exc:  # noqa: BLE001
            logging.getLogger(__name__).warning(
                "Detail normalisation failed: %s", exc
            )
            return details
        return normalized or details

    def _encode_details(self, details: List[str]) -> List[ImageDetail]:
        if not details:
            return []
        if self.segment_text_encoder is None:
            logging.getLogger(__name__).warning(
                "Segment text encoder unavailable; skipping detail assignments."
            )
            return []
        try:
            embeddings = self.segment_text_encoder.encode(details)
        except Exception as exc:  # noqa: BLE001
            logging.getLogger(__name__).warning(
                "Failed to encode detail texts: %s", exc
            )
            return []
        return [
            ImageDetail(text=detail, embedding=embedding)
            for detail, embedding in zip(details, embeddings)
        ]

    def _assign_details_to_segments(
        self,
        details: List[ImageDetail],
        segments: List[SegmentDescriptor],
    ) -> None:
        if not details or not segments:
            return
        available = [idx for idx, seg in enumerate(segments) if seg.clip_embedding is not None]
        if not available:
            return
        threshold = self.config.segment_descriptors.token_assignment_threshold
        exclusive = self.config.segment_descriptors.exclusive_assignment
        used_segments: set[int] = set()
        for detail_idx, detail in enumerate(details):
            best_idx: Optional[int] = None
            best_score = -1.0
            for seg_idx in available:
                if exclusive and seg_idx in used_segments:
                    continue
                clip_embedding = segments[seg_idx].clip_embedding
                if clip_embedding is None:
                    continue
                score = float(
                    np.clip(np.dot(detail.embedding, clip_embedding), -1.0, 1.0)
                )
                if score > best_score:
                    best_idx = seg_idx
                    best_score = score
            if best_idx is not None and best_score >= threshold:
                detail.segment_index = best_idx
                detail.assignment_score = best_score
                segments[best_idx].detail_index = detail_idx
                segments[best_idx].detail_text = detail.text
                segments[best_idx].detail_score = best_score
                if exclusive:
                    used_segments.add(best_idx)

    # ------------------------------------------------------------------
    # Public helpers for notebooks / UI extensions
    # ------------------------------------------------------------------

    def collect_details(self, captions: List[str]) -> List[str]:
        return self._collect_detail_texts(captions)

    def encode_detail_texts(self, details: List[str]) -> List[ImageDetail]:
        return self._encode_details(details)

    def assign_details(self, details: List[ImageDetail], segments: List[SegmentDescriptor]) -> None:
        self._assign_details_to_segments(details, segments)

    def _analyze_segments(
        self,
        query_segments: List[SegmentDescriptor],
        query_details: List[ImageDetail],
        reference_segments: List[SegmentDescriptor],
        reference_details: List[ImageDetail],
    ) -> SegmentAnalysis:
        if not query_segments or not reference_segments:
            return SegmentAnalysis(similarity=0.0, matches=[], clip_similarity=0.0, visual_similarity=0.0)

        def build_lookup(
            segments: List[SegmentDescriptor], details: List[ImageDetail]
        ) -> Dict[str, tuple[ImageDetail, SegmentDescriptor]]:
            mapping: Dict[str, tuple[ImageDetail, SegmentDescriptor]] = {}
            for detail in details:
                if detail.segment_index is None:
                    continue
                if detail.segment_index >= len(segments):
                    continue
                segment = segments[detail.segment_index]
                current = mapping.get(detail.text)
                if current is None or detail.assignment_score > current[0].assignment_score:
                    mapping[detail.text] = (detail, segment)
            return mapping

        query_map = build_lookup(query_segments, query_details)
        reference_map = build_lookup(reference_segments, reference_details)
        shared_details = [
            detail
            for detail in query_map.keys()
            if detail in reference_map
        ]
        if not shared_details:
            return SegmentAnalysis(similarity=0.0, matches=[], clip_similarity=0.0, visual_similarity=0.0)

        scoring_cfg = self.config.scoring
        clip_weight = scoring_cfg.segment_clip_weight
        visual_weight = scoring_cfg.segment_visual_weight
        weight_sum = clip_weight + visual_weight
        if weight_sum <= 0:
            clip_factor = visual_factor = 0.0
        else:
            clip_factor = clip_weight / weight_sum
            visual_factor = visual_weight / weight_sum

        matches: List[SegmentMatch] = []
        total_combined = 0.0
        total_clip = 0.0
        total_visual = 0.0
        clip_matches = 0
        visual_matches = 0

        for detail_text in shared_details:
            q_detail, q_segment = query_map[detail_text]
            r_detail, r_segment = reference_map[detail_text]

            clip_score = None
            if (
                q_segment.clip_embedding is not None
                and r_segment.clip_embedding is not None
            ):
                clip_score = float(
                    np.clip(
                        np.dot(q_segment.clip_embedding, r_segment.clip_embedding),
                        -1.0,
                        1.0,
                    )
                )

            visual_score = None
            if (
                q_segment.visual_embedding is not None
                and r_segment.visual_embedding is not None
            ):
                visual_score = float(
                    np.clip(
                        np.dot(
                            q_segment.visual_embedding,
                            r_segment.visual_embedding,
                        ),
                        -1.0,
                        1.0,
                    )
                )

            base_similarity = 0.0
            if clip_score is not None:
                base_similarity += clip_factor * clip_score
            if visual_score is not None:
                base_similarity += visual_factor * visual_score

            assignment_bonus = scoring_cfg.segment_overlap_bonus * (
                (q_detail.assignment_score + r_detail.assignment_score) / 2.0
            )
            combined = float(np.clip(base_similarity + assignment_bonus, -1.0, 1.0))

            total_combined += combined
            if clip_score is not None:
                total_clip += clip_score
                clip_matches += 1
            if visual_score is not None:
                total_visual += visual_score
                visual_matches += 1

            matches.append(
                SegmentMatch(
                    query_index=q_detail.segment_index or -1,
                    reference_index=r_detail.segment_index or -1,
                    score=combined,
                    query_mask=q_segment.mask,
                    reference_mask=r_segment.mask,
                    detail_text=detail_text,
                    detail_query_score=q_detail.assignment_score,
                    detail_reference_score=r_detail.assignment_score,
                    clip_score=clip_score,
                    visual_score=visual_score,
                    query_clip_embedding=q_segment.clip_embedding,
                    reference_clip_embedding=r_segment.clip_embedding,
                )
            )

        matched = len(matches)
        if matched == 0:
            return SegmentAnalysis(similarity=0.0, matches=[], clip_similarity=0.0, visual_similarity=0.0)

        similarity = total_combined / matched
        clip_similarity = total_clip / clip_matches if clip_matches else 0.0
        visual_similarity = total_visual / visual_matches if visual_matches else 0.0
        return SegmentAnalysis(
            similarity=float(similarity),
            matches=matches,
            clip_similarity=float(clip_similarity),
            visual_similarity=float(visual_similarity),
        )

    def _render_segment_crop(
        self, image: Image.Image, mask: np.ndarray
    ) -> Optional[Image.Image]:
        mask_bool = np.asarray(mask, dtype=bool)
        if not mask_bool.any():
            return None
        ys, xs = np.nonzero(mask_bool)
        y0 = int(ys.min())
        y1 = int(ys.max()) + 1
        x0 = int(xs.min())
        x1 = int(xs.max()) + 1
        margin = max(2, int(0.02 * min(image.size)))
        width, height = image.size
        x0 = max(0, x0 - margin)
        y0 = max(0, y0 - margin)
        x1 = min(width, x1 + margin)
        y1 = min(height, y1 + margin)
        if x0 >= x1 or y0 >= y1:
            return None
        crop = image.crop((x0, y0, x1, y1))
        if not self.config.segment_descriptors.apply_mask:
            return crop
        mask_crop = mask_bool[y0:y1, x0:x1]
        crop_array = np.array(
            crop.convert("RGB"), dtype=np.uint8, copy=True
        )
        background_value = (
            255 if self.config.segment_descriptors.mask_background == "white" else 0
        )
        crop_array[~mask_crop] = background_value
        return Image.fromarray(crop_array)

    @staticmethod
    def _extract_tokens(caption: Optional[str]) -> Tuple[str, ...]:
        if not caption:
            return tuple()
        normalized = caption.replace(" and ", ",").replace(" и ", ",")
        normalized = normalized.replace(";", ",")
        tokens: List[str] = []
        for raw in normalized.split(","):
            token = raw.strip().lower().strip(". ")
            if not token:
                continue
            if token not in tokens:
                tokens.append(token)
        return tuple(tokens)

    def _describe_image(self, image: Image.Image) -> List[str]:
        if self.vlm is None:
            return []
        try:
            return self.vlm.describe(image)
        except Exception as exc:  # noqa: BLE001
            logging.getLogger(__name__).warning("VLM caption failed: %s", exc)
            return []

    def _embed_metadata_text(self, metadata: Dict[str, Any]) -> Optional[np.ndarray]:
        if not metadata or self.text_embedder is None:
            return None
        text = self._metadata_to_text(metadata)
        if not text:
            return None
        vector = self.text_embedder.encode([text])[0]
        return vector.astype(np.float32)

    def _metadata_to_text(self, metadata: Dict[str, Any]) -> str:
        if not metadata:
            return ""
        parts = []
        for key in ("brand", "model", "category", "period"):
            value = metadata.get(key)
            if value:
                parts.append(f"{key}: {value}")
        captions = metadata.get("captions")
        if isinstance(captions, (list, tuple)):
            parts.extend(str(cap) for cap in captions if cap)
        else:
            caption = metadata.get("caption")
            if caption:
                parts.append(str(caption))
        notes = metadata.get("notes") or metadata.get("description")
        if notes:
            parts.append(f"notes: {notes}")
        if not parts:
            parts.extend(f"{k}: {v}" for k, v in metadata.items() if v)
        return ". ".join(parts)

    def _lookup_metadata(self, image_path: Path) -> Dict[str, Any]:
        key = image_path.name
        if key in self.metadata_table:
            return self.metadata_table[key]
        try:
            parent_key = str(image_path.relative_to(self.config.dataset.reference_root))
        except ValueError:
            return {}
        return self.metadata_table.get(parent_key, {})

    def list_reference_items(self) -> List[Dict[str, Any]]:
        """Return lightweight info about the references for UI use."""

        summaries: List[Dict[str, Any]] = []
        for item in self.library.items:
            summaries.append(
                {
                    "id": item.id,
                    "path": str(item.image_path),
                    "captions": item.metadata.get("details")
                    or item.metadata.get("captions", []),
                }
            )
        return summaries

    def update_reference_details(self, item_id: int, details: List[str]) -> None:
        """Update stored textual descriptors for a reference item."""

        item = self.library.get_item(item_id)
        cleaned = [detail.strip() for detail in details if detail and detail.strip()]
        if cleaned:
            item.metadata["details"] = cleaned
            item.metadata["captions"] = cleaned
            item.metadata["caption"] = ", ".join(cleaned)
        else:
            item.metadata.pop("details", None)
            item.metadata.pop("captions", None)
            item.metadata.pop("caption", None)
        item.text_embedding = self._embed_metadata_text(item.metadata)
        self.metadata_table[item.image_path.name] = item.metadata


__all__ = ["AuthenticityPipeline"]
