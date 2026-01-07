from __future__ import annotations

from typing import Iterable, List

import numpy as np
import torch
from transformers import CLIPModel, CLIPTokenizer

from ..config import SegmentDescriptorSettings


class CLIPTextEncoder:
    """Lightweight wrapper around CLIP text encoder for detail embeddings."""

    def __init__(self, settings: SegmentDescriptorSettings):
        self.settings = settings
        self.device = torch.device(settings.device)
        model_name = settings.clip_model_name
        self.tokenizer = CLIPTokenizer.from_pretrained(model_name)
        self.model = CLIPModel.from_pretrained(
            model_name,
            use_safetensors=True,
        ).to(self.device)
        self.model.eval()
        self.normalize = settings.normalize

    def encode(self, texts: Iterable[str]) -> np.ndarray:
        inputs = self.tokenizer(list(texts), return_tensors="pt", padding=True, truncation=True)
        input_ids = inputs["input_ids"].to(self.device)
        attention_mask = inputs["attention_mask"].to(self.device)
        with torch.inference_mode():
            features = self.model.get_text_features(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )
            if self.normalize:
                features = torch.nn.functional.normalize(features, p=2, dim=-1)
        return features.detach().cpu().numpy().astype(np.float32)


__all__ = ["CLIPTextEncoder"]
