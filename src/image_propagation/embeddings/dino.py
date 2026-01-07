from __future__ import annotations

import math
from typing import Dict

import torch
from torch import Tensor, nn

from .base import BaseImageEmbedder, EmbeddingOutput
from ..config import ImageEmbedderSettings


# Mapping from user-friendly aliases to torch.hub entries
_SUPPORTED_MODELS: Dict[str, str] = {
    "dinov2_vits14": "dinov2_vits14",
    "dinov2_vits14_lc": "dinov2_vits14_lc",
    "dinov2_vits14_reg": "dinov2_vits14_reg",
    "dinov2_vits14_reg_lc": "dinov2_vits14_reg_lc",
    "dinov2_vitb14": "dinov2_vitb14",
    "dinov2_vitb14_lc": "dinov2_vitb14_lc",
    "dinov2_vitb14_reg": "dinov2_vitb14_reg",
    "dinov2_vitb14_reg_lc": "dinov2_vitb14_reg_lc",
    "dinov2_vitg14": "dinov2_vitg14",
    "dinov2_vitg14_lc": "dinov2_vitg14_lc",
    "dinov2_vitg14_reg": "dinov2_vitg14_reg",
    "dinov2_vitg14_reg_lc": "dinov2_vitg14_reg_lc",
    "dinov2_vitl14": "dinov2_vitl14",
    "dinov2_vitl14_lc": "dinov2_vitl14_lc",
    "dinov2_vitl14_reg": "dinov2_vitl14_reg",
    "dinov2_vitl14_reg_lc": "dinov2_vitl14_reg_lc",
}


class DINOv2Embedder(BaseImageEmbedder):
    """Wrapper around torch.hub DINOv2 checkpoints to expose patch-level features."""

    def __init__(self, config: ImageEmbedderSettings):
        if config.model_name not in _SUPPORTED_MODELS:
            raise ValueError(
                f"Unsupported dinov2 checkpoint '{config.model_name}'. Available: {list(_SUPPORTED_MODELS)}"
            )
        super().__init__(config)

    def _build_model(self) -> nn.Module:
        hub_id = _SUPPORTED_MODELS[self.config.model_name]
        model = torch.hub.load(
            "facebookresearch/dinov2",
            hub_id,
            pretrained=True,
            trust_repo=True,
        )
        backbone = getattr(model, "backbone", model)
        if not hasattr(backbone, "forward_features"):
            raise RuntimeError("Loaded DINOv2 model does not expose forward_features")
        backbone.eval()
        return backbone

    def _forward(self, batch: Tensor) -> EmbeddingOutput:
        features = self.model.forward_features(batch)
        if isinstance(features, tuple):
            raise RuntimeError("Unexpected tuple output from DINOv2 model")
        if isinstance(features, dict):
            global_embedding = features.get("x_norm_clstoken")
            if global_embedding is None:
                global_embedding = features.get("cls_token")
            patch_embeddings = features.get("x_norm_patchtokens")
            if patch_embeddings is None:
                patch_embeddings = features.get("patch_tokens")
            attention_map = features.get("attn")
        else:
            global_embedding = features
            patch_embeddings = None
            attention_map = None

        if global_embedding is None:
            raise RuntimeError("DINOv2 forward_features did not return a global embedding")

        if attention_map is not None:
            attention_map = attention_map.mean(dim=1)
            attention_map = attention_map[:, 0, 1:]
            if patch_embeddings is not None:
                patch_count = patch_embeddings.shape[1]
                grid_size = int(math.sqrt(patch_count))
                attention_map = attention_map.view(batch.shape[0], grid_size, grid_size)
            else:
                attention_map = None

        return EmbeddingOutput(
            global_embedding=global_embedding,
            patch_embeddings=patch_embeddings,
            attention_map=attention_map,
        )


__all__ = ["DINOv2Embedder"]
