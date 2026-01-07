from __future__ import annotations

from typing import Iterable

import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from .base import BaseImageEmbedder, EmbeddingOutput
from ..config import ImageEmbedderSettings


class CLIPVisionEmbedder(BaseImageEmbedder):
    """CLIP-based image embedder suited for global retrieval signals."""

    def _build_model(self) -> CLIPModel:  # type: ignore[override]
        self.processor = CLIPProcessor.from_pretrained(self.config.model_name)
        model = CLIPModel.from_pretrained(
            self.config.model_name,
            use_safetensors=True,
        )
        return model

    def _build_transform(self):  # type: ignore[override]
        # Transformation handled by the CLIP processor
        return None

    def _forward(self, batch: torch.Tensor) -> EmbeddingOutput:  # type: ignore[override]
        raise NotImplementedError(
            "CLIPVisionEmbedder relies on the custom embed_batch implementation."
        )

    def embed_batch(self, images: Iterable[Image.Image]) -> EmbeddingOutput:  # type: ignore[override]
        pil_images = list(images)
        inputs = self.processor(images=pil_images, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(self.device)
        with torch.inference_mode():
            vision_outputs = self.model.vision_model(
                pixel_values=pixel_values,
                output_hidden_states=True,
            )
            pooled_output = vision_outputs.pooler_output
            patch_embeddings = vision_outputs.last_hidden_state[:, 1:, :]
            global_embedding = self.model.visual_projection(pooled_output)
            if self.config.normalize:
                global_embedding = torch.nn.functional.normalize(global_embedding, p=2, dim=-1)
                patch_embeddings = torch.nn.functional.normalize(patch_embeddings, p=2, dim=-1)
        return EmbeddingOutput(
            global_embedding=global_embedding,
            patch_embeddings=patch_embeddings,
            attention_map=None,
        )


__all__ = ["CLIPVisionEmbedder"]
