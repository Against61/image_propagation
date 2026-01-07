from __future__ import annotations

import abc
from dataclasses import dataclass
from typing import Iterable, List, Literal, Optional

import numpy as np
import torch
from PIL import Image
from torch import Tensor, nn
from torchvision import transforms

from ..config import ImageEmbedderSettings


@dataclass
class EmbeddingOutput:
    """Container for the different embedding modalities produced by an encoder."""

    global_embedding: Tensor
    patch_embeddings: Optional[Tensor]
    attention_map: Optional[Tensor]

    def to_numpy(self) -> "EmbeddingOutput":
        return EmbeddingOutput(
            global_embedding=self.global_embedding.detach().cpu().numpy(),
            patch_embeddings=None
            if self.patch_embeddings is None
            else self.patch_embeddings.detach().cpu().numpy(),
            attention_map=None
            if self.attention_map is None
            else self.attention_map.detach().cpu().numpy(),
        )


class BaseImageEmbedder(abc.ABC):
    """Base class that wraps a vision encoder and exposes embedding utilities."""

    def __init__(self, config: ImageEmbedderSettings):
        self.config = config
        self.device = torch.device(config.device)
        self.model = self._build_model().to(self.device)
        self.model.eval()
        self.transform = self._build_transform()

    @abc.abstractmethod
    def _build_model(self) -> nn.Module:
        """Instantiate the underlying model."""

    @abc.abstractmethod
    def _forward(self, batch: Tensor) -> EmbeddingOutput:
        """Forward pass returning embeddings for the provided batch."""

    def _build_transform(self) -> transforms.Compose:
        """Standard image preprocessing pipeline shared by most ViTs."""

        return transforms.Compose(
            [
                transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ]
        )

    def embed(self, image: Image.Image) -> EmbeddingOutput:
        """Compute embeddings for a single PIL image."""

        batch = self.embed_batch([image])
        return EmbeddingOutput(
            global_embedding=batch.global_embedding[0],
            patch_embeddings=None
            if batch.patch_embeddings is None
            else batch.patch_embeddings[0],
            attention_map=None
            if batch.attention_map is None
            else batch.attention_map[0],
        )

    def embed_batch(self, images: Iterable[Image.Image]) -> EmbeddingOutput:
        """Compute embeddings for a batch of PIL images."""

        tensor_batch = torch.stack([self.transform(img) for img in images]).to(self.device)
        with torch.inference_mode():
            outputs = self._forward(tensor_batch)
            if self.config.normalize:
                outputs.global_embedding = nn.functional.normalize(
                    outputs.global_embedding, p=2, dim=-1
                )
                if outputs.patch_embeddings is not None:
                    outputs.patch_embeddings = nn.functional.normalize(
                        outputs.patch_embeddings, p=2, dim=-1
                    )
        return outputs


def build_image_embedder(config: ImageEmbedderSettings) -> BaseImageEmbedder:
    """Factory for creating an image embedder based on configuration."""

    model_type: Literal["dinov2", "vit_clip", "siglip"] = config.model_type
    if model_type == "dinov2":
        from .dino import DINOv2Embedder

        return DINOv2Embedder(config)
    if model_type == "vit_clip":
        from .clip import CLIPVisionEmbedder

        return CLIPVisionEmbedder(config)
    if model_type == "siglip":
        from .siglip import SiglipImageEmbedder

        return SiglipImageEmbedder(config)
    raise ValueError(f"Unsupported image embedder type: {model_type}")


__all__ = [
    "EmbeddingOutput",
    "BaseImageEmbedder",
    "build_image_embedder",
]
