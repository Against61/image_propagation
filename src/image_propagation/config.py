from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional

import torch
from pydantic import BaseModel, Field, validator


class ImageEmbedderSettings(BaseModel):
    """Configuration for a vision encoder used to create global embeddings."""

    model_type: Literal["dinov2", "vit_clip", "siglip"] = "dinov2"
    model_name: str = Field(
        default="dinov2_vits14",
        description="Name of the pretrained checkpoint to load",
    )
    layer: Optional[str] = Field(
        default=None,
        description="Optional intermediate layer to tap into for embeddings.",
    )
    device: str = Field(
        default="cuda" if torch.cuda.is_available() else "cpu",
        description="Device to run the encoder on.",
    )
    normalize: bool = Field(
        default=True,
        description="Whether to L2-normalize output vectors for cosine similarity.",
    )

    @validator("model_name")
    def _ensure_model(cls, value: str, values: dict[str, object]) -> str:
        model_type = values.get("model_type")
        if model_type == "dinov2" and not value.startswith("dinov2"):
            raise ValueError("DINOv2 models must start with the 'dinov2' prefix")
        if model_type == "vit_clip" and "clip" not in value.lower():
            raise ValueError("CLIP-based models must contain 'clip' in the name")
        if model_type == "siglip" and "siglip" not in value.lower():
            raise ValueError("SigLIP models must contain 'siglip' in the name")
        return value


class TextEmbedderSettings(BaseModel):
    """Configuration for the optional text embedder."""

    enabled: bool = True
    model_name: str = Field(
        default="sentence-transformers/all-mpnet-base-v2",
        description="Sentence-transformer checkpoint for textual attributes.",
    )
    device: str = Field(
        default="cuda" if torch.cuda.is_available() else "cpu",
        description="Device for the text encoder.",
    )
    normalize: bool = True


class VLMSettings(BaseModel):
    """Configuration for the vision-language captioning model."""

    enabled: bool = True
    model_name: str = Field(
        default="Salesforce/blip-image-captioning-base",
        description="Pretrained VLM checkpoint used for automatic captioning.",
    )
    backend: Literal["transformers", "openai"] = Field(
        default="transformers",
        description="Provider backend: 'transformers' uses Hugging Face pipelines, 'openai' calls the ChatGPT API.",
    )
    device: str = Field(
        default="cuda" if torch.cuda.is_available() else "cpu",
        description="Device for caption generation.",
    )
    num_captions: int = Field(
        default=3,
        description="Number of caption hypotheses to generate per image.",
    )
    max_length: int = Field(
        default=32,
        description="Maximum length of generated captions.",
    )
    temperature: float = Field(
        default=0.2,
        ge=0.0,
        le=1.0,
        description="Sampling temperature when querying language models that support it.",
    )
    prompt: str = Field(
        default="Describe the sneaker and list its notable parts separated by commas.",
        description="Instruction passed to the captioning model for whole-image descriptions.",
    )
    segment_prompt: str = Field(
        default="List the visible sneaker details inside the crop separated by commas.",
        description="Instruction passed to the captioning model when describing individual segments.",
    )
    system_prompt: str = Field(
        default="You are an expert describing sneaker visuals for retrieval. Respond with short, comma-separated noun phrases.",
        description="Optional system message for chat-based VLM backends.",
    )
    api_key_env: str = Field(
        default="OPENAI_API_KEY",
        description="Environment variable containing the API key used when backend='openai'.",
    )
    detail_normalization_enabled: bool = Field(
        default=False,
        description="Whether to canonicalise generated detail tokens via a secondary language-model pass.",
    )
    detail_normalization_prompt: str = Field(
        default=(
            "You will receive a comma-separated list of sneaker visual details. "
            "Merge duplicates, harmonise wording, and respond with 5-10 short, comma-separated noun phrases "
            "optimised for matching similar shoes (e.g. 'green leather upper, white embroidered nike logo'). "
            "Always respond in lowercase without numbering."
        ),
        description="Instruction used when normalising detail descriptors.",
    )
    detail_normalization_model: Optional[str] = Field(
        default=None,
        description="Override model for detail normalisation; defaults to main model if omitted.",
    )
    detail_normalization_temperature: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Sampling temperature for detail normalisation requests.",
    )


class SegmentDescriptorSettings(BaseModel):
    """Settings controlling per-segment descriptor extraction."""

    clip_model_type: Literal["vit_clip", "siglip"] = "siglip"
    clip_model_name: str = Field(
        default="google/siglip-base-patch16-384",
        description="Name of the vision encoder used for segment embeddings.",
    )
    device: str = Field(
        default="cuda" if torch.cuda.is_available() else "cpu",
        description="Device for the segment-level CLIP encoder.",
    )
    normalize: bool = True
    apply_mask: bool = True
    mask_background: Literal["white", "black"] = "white"
    min_area_ratio: float = Field(
        default=0.01,
        description="Discard segments smaller than this fraction of the image area.",
    )
    token_assignment_threshold: float = Field(
        default=0.25,
        description="Minimum CLIP cosine similarity required to bind a textual detail to a segment.",
    )
    exclusive_assignment: bool = Field(
        default=True,
        description="Ensure each segment is linked to at most one textual detail.",
    )

    @validator("min_area_ratio")
    def _valid_min_area(cls, value: float) -> float:
        if not 0.0 <= value <= 1.0:
            raise ValueError("min_area_ratio must be between 0 and 1")
        return value

    @validator("token_assignment_threshold")
    def _valid_token_threshold(cls, value: float) -> float:
        if not -1.0 <= value <= 1.0:
            raise ValueError("token_assignment_threshold must be between -1 and 1")
        return value


class SegmentationSettings(BaseModel):
    """Settings for geometric or SAM-based segmentation."""

    method: Literal["sam", "slic"] = "sam"
    enabled: bool = True
    max_segments: int = 5
    sam_model: str = "vit_b"
    sam_checkpoint: Optional[Path] = None
    device: str = Field(
        default="cuda" if torch.cuda.is_available() else "cpu",
        description="Device to run the segmentation model on.",
    )
    slic_segments: int = 50
    points_per_side: int = 32
    pred_iou_thresh: float = 0.8
    stability_score_thresh: float = 0.85

    @validator("sam_checkpoint", pre=True)
    def _expand_checkpoint(cls, value: Optional[str | Path]) -> Optional[Path]:
        if value is None:
            return None
        return Path(value).expanduser().resolve()


class PreprocessingSettings(BaseModel):
    """Image-level preprocessing options."""

    remove_background: bool = False
    background_color: Literal["white", "black"] = "white"



class IndexSettings(BaseModel):
    """Configuration for retrieval index built on top of reference embeddings."""

    index_type: Literal["faiss", "sklearn"] = "faiss"
    use_gpu: bool = False
    n_probes: int = 10
    rebuild_on_start: bool = True


class ScoringSettings(BaseModel):
    """Weights and thresholds for the authenticity scoring logic."""

    global_similarity_weight: float = 0.5
    segment_similarity_weight: float = 0.4
    metadata_similarity_weight: float = 0.1
    novelty_penalty: float = 0.15
    decision_threshold: float = 0.58
    distance_metric: Literal["cosine", "euclidean"] = "cosine"
    segment_clip_weight: float = 0.6
    segment_visual_weight: float = 0.4
    segment_overlap_bonus: float = 0.05
    segment_require_text_overlap: bool = True
    segment_min_token_overlap: int = 1

    @validator("segment_clip_weight", "segment_visual_weight")
    def _weights_non_negative(cls, value: float) -> float:
        if value < 0.0:
            raise ValueError("Segment similarity weights must be non-negative")
        return value

    @validator("segment_min_token_overlap")
    def _min_overlap_non_negative(cls, value: int) -> int:
        if value < 0:
            raise ValueError("segment_min_token_overlap must be non-negative")
        return value


class DatasetSettings(BaseModel):
    """Location of reference data used to represent genuine examples."""

    reference_root: Path = Path("data/reference/original")
    metadata_path: Optional[Path] = Path("data/reference/metadata.jsonl")

    @validator("reference_root", pre=True)
    def _expand_path(cls, value: Path | str) -> Path:
        return Path(value).expanduser().resolve()

    @validator("metadata_path", pre=True)
    def _expand_optional_path(cls, value: Optional[Path | str]) -> Optional[Path]:
        return None if value is None else Path(value).expanduser().resolve()


class PipelineSettings(BaseModel):
    """Top-level configuration used by the prototype pipeline."""

    embeddings: ImageEmbedderSettings = ImageEmbedderSettings()
    index: IndexSettings = IndexSettings()
    scoring: ScoringSettings = ScoringSettings()
    text_embeddings: TextEmbedderSettings = TextEmbedderSettings()
    vlm: VLMSettings = VLMSettings()
    segmentation: SegmentationSettings = SegmentationSettings()
    segment_descriptors: SegmentDescriptorSettings = SegmentDescriptorSettings()
    preprocessing: PreprocessingSettings = PreprocessingSettings()
    dataset: DatasetSettings = DatasetSettings()
    cache_dir: Path = Path("data/cache")

    @validator("cache_dir", pre=True)
    def _expand_cache_dir(cls, value: Path | str) -> Path:
        return Path(value).expanduser().resolve()


DEFAULT_PIPELINE_CONFIG = PipelineSettings()

__all__ = [
    "PipelineSettings",
    "ImageEmbedderSettings",
    "TextEmbedderSettings",
    "VLMSettings",
    "SegmentationSettings",
    "SegmentDescriptorSettings",
    "PreprocessingSettings",
    "IndexSettings",
    "DatasetSettings",
    "ScoringSettings",
    "DEFAULT_PIPELINE_CONFIG",
]
