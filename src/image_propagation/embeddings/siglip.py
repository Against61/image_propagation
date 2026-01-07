from __future__ import annotations

from typing import Iterable

import numpy as np
import torch
from PIL import Image
from transformers import SiglipModel, SiglipProcessor

from .base import BaseImageEmbedder, EmbeddingOutput
from ..config import ImageEmbedderSettings, SegmentDescriptorSettings


class SiglipImageEmbedder(BaseImageEmbedder):
    """SigLIP-based image embedder using Hugging Face transformers."""

    def _build_model(self) -> SiglipModel:  # type: ignore[override]
        self.processor = SiglipProcessor.from_pretrained(self.config.model_name)
        model = SiglipModel.from_pretrained(self.config.model_name)
        model.to(self.config.device)
        return model

    def _build_transform(self):  # type: ignore[override]
        return None  # handled by SiglipProcessor

    def _forward(self, batch: torch.Tensor) -> EmbeddingOutput:  # type: ignore[override]
        raise NotImplementedError(
            "SiglipImageEmbedder relies on embed_batch; call embed(image) or embed_batch directly."
        )

    def embed_batch(self, images: Iterable[Image.Image]) -> EmbeddingOutput:  # type: ignore[override]
        pil_images = list(images)
        inputs = self.processor(images=pil_images, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(self.device)
        with torch.inference_mode():
            image_embeds = self.model.get_image_features(pixel_values=pixel_values)
            if self.config.normalize:
                image_embeds = torch.nn.functional.normalize(image_embeds, p=2, dim=-1)
        return EmbeddingOutput(
            global_embedding=image_embeds,
            patch_embeddings=None,
            attention_map=None,
        )


class SiglipTextEncoder:
    """Text encoder counterpart for SigLIP."""

    def __init__(self, settings: SegmentDescriptorSettings):
        self.settings = settings
        self.processor = SiglipProcessor.from_pretrained(settings.clip_model_name)
        self.model = SiglipModel.from_pretrained(settings.clip_model_name)
        self.device = torch.device(settings.device)
        self.model.to(self.device)
        self.model.eval()
        self.normalize = settings.normalize

    def encode(self, texts: Iterable[str]) -> np.ndarray:
        text_list = list(texts)
        inputs = self.processor(
            text=text_list,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        input_ids = inputs["input_ids"].to(self.device)
        attention_mask = inputs.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.device)
        with torch.inference_mode():
            text_embeds = self.model.get_text_features(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )
            if self.normalize:
                text_embeds = torch.nn.functional.normalize(text_embeds, p=2, dim=-1)
        return text_embeds.cpu().numpy().astype(np.float32)


__all__ = ["SiglipImageEmbedder", "SiglipTextEncoder"]
