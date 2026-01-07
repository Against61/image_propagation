from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np

from ..config import ScoringSettings
from .library import ReferenceLibrary, ReferenceItem
from .index import RetrievalResult


@dataclass
class SegmentMatch:
    query_index: int
    reference_index: int
    score: float
    query_mask: np.ndarray
    reference_mask: np.ndarray
    detail_text: Optional[str] = None
    detail_query_score: Optional[float] = None
    detail_reference_score: Optional[float] = None
    query_clip_embedding: Optional[np.ndarray] = None
    reference_clip_embedding: Optional[np.ndarray] = None
    clip_score: Optional[float] = None
    visual_score: Optional[float] = None


@dataclass
class SegmentAnalysis:
    similarity: float
    matches: List[SegmentMatch]
    clip_similarity: float = 0.0
    visual_similarity: float = 0.0


@dataclass
class ComponentScores:
    global_similarity: float
    segment_similarity: float
    metadata_similarity: float
    novelty_penalty: float


@dataclass
class AuthenticityVerdict:
    score: float
    is_genuine: bool
    threshold: float
    components: ComponentScores
    top_match: Optional[RetrievalResult]
    explanation: str
    query_descriptors: Optional[List[str]] = None
    reference_descriptors: Optional[List[str]] = None
    segment_matches: Optional[List[SegmentMatch]] = None
    query_image: Optional[np.ndarray] = None
    reference_image: Optional[np.ndarray] = None
    segment_clip_similarity: Optional[float] = None
    segment_visual_similarity: Optional[float] = None


class AuthenticityScorer:
    """Aggregates evidence from global, segment-level and metadata evidence."""

    def __init__(self, settings: ScoringSettings, reference_library: ReferenceLibrary):
        self.settings = settings
        self.library = reference_library

    def score(
        self,
        query_global: np.ndarray,
        retrieved: List[RetrievalResult],
        query_metadata: Optional[Dict[str, Any]] = None,
        query_text_embedding: Optional[np.ndarray] = None,
        query_descriptors: Optional[List[str]] = None,
        reference_descriptors: Optional[List[str]] = None,
        segment_analysis: Optional[SegmentAnalysis] = None,
    ) -> AuthenticityVerdict:
        if not retrieved:
            raise ValueError("Retrieval results are required for scoring")

        best_match = retrieved[0]
        reference_item = self.library.get_item(best_match.id)
        global_similarity = float(best_match.score)
        metadata_similarity = self._compute_metadata_similarity(
            query_metadata,
            reference_item,
            query_text_embedding,
        )
        segment_similarity = 0.0
        segment_matches: List[SegmentMatch] = []
        segment_clip_similarity: Optional[float] = None
        segment_visual_similarity: Optional[float] = None
        if segment_analysis is not None:
            segment_similarity = segment_analysis.similarity
            segment_matches = segment_analysis.matches
            segment_clip_similarity = segment_analysis.clip_similarity
            segment_visual_similarity = segment_analysis.visual_similarity
        novelty_penalty = self.settings.novelty_penalty * max(
            0.0, 1.0 - global_similarity
        )

        final_score = (
            self.settings.global_similarity_weight * global_similarity
            + self.settings.segment_similarity_weight * segment_similarity
            + self.settings.metadata_similarity_weight * metadata_similarity
            - novelty_penalty
        )

        explanation = self._build_explanation(
            reference_item,
            global_similarity,
            segment_similarity,
            metadata_similarity,
            segment_analysis,
        )

        return AuthenticityVerdict(
            score=final_score,
            is_genuine=final_score >= self.settings.decision_threshold,
            threshold=self.settings.decision_threshold,
            components=ComponentScores(
                global_similarity=global_similarity,
                segment_similarity=segment_similarity,
                metadata_similarity=metadata_similarity,
                novelty_penalty=novelty_penalty,
            ),
            top_match=best_match,
            explanation=explanation,
            query_descriptors=query_descriptors,
            reference_descriptors=(
                reference_descriptors
                if reference_descriptors is not None
                else (
                    reference_item.metadata.get("details")
                    or reference_item.metadata.get("captions")
                    if reference_item.metadata
                    else None
                )
            ),
            segment_matches=segment_matches,
            segment_clip_similarity=segment_clip_similarity,
            segment_visual_similarity=segment_visual_similarity,
        )

    def _compute_metadata_similarity(
        self,
        query_metadata: Optional[Dict[str, Any]],
        reference_item: ReferenceItem,
        query_text_embedding: Optional[np.ndarray],
    ) -> float:
        equality_score = 0.0
        available_keys = 0
        if query_metadata:
            match_meta = reference_item.metadata or {}
        else:
            match_meta = {}
        if query_metadata:
            keys = ["brand", "model", "category"]
            matches = []
            for key in keys:
                if key in query_metadata:
                    available_keys += 1
                    matches.append(
                        1.0 if query_metadata.get(key) == match_meta.get(key) else 0.0
                    )
            if available_keys:
                equality_score = float(sum(matches) / available_keys)
        text_score = 0.0
        if (
            query_text_embedding is not None
            and getattr(reference_item, "text_embedding", None) is not None
        ):
            text_score = float(
                np.clip(
                    np.dot(query_text_embedding, reference_item.text_embedding),
                    -1.0,
                    1.0,
                )
            )
        if equality_score and text_score:
            return (equality_score + text_score) / 2.0
        if text_score:
            return text_score
        return equality_score

    def _build_explanation(
        self,
        reference_item: ReferenceItem,
        global_similarity: float,
        segment_similarity: float,
        metadata_similarity: float,
        segment_analysis: Optional[SegmentAnalysis],
    ) -> str:
        path = reference_item.image_path
        explanation = (
            f"Top match {path} with global similarity {global_similarity:.2f}, "
            f"segment similarity {segment_similarity:.2f}, text/metadata similarity {metadata_similarity:.2f}."
        )
        if segment_analysis is not None and segment_analysis.matches:
            explanation += (
                f" Segment cues — CLIP: {segment_analysis.clip_similarity:.2f}, "
                f"visual: {segment_analysis.visual_similarity:.2f}."
            )
        return explanation


__all__ = [
    "AuthenticityScorer",
    "AuthenticityVerdict",
    "ComponentScores",
    "SegmentMatch",
    "SegmentAnalysis",
]
