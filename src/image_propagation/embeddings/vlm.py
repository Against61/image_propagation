from __future__ import annotations

import base64
import os
from io import BytesIO
from typing import List

from PIL import Image

from ..config import VLMSettings


class VisionLanguageAnnotator:
    """Generates textual descriptions for images using a vision-language model."""

    def __init__(self, config: VLMSettings):
        self.config = config
        self.backend = config.backend
        self.generator = None
        self.client = None

        if self.backend == "transformers":
            from transformers import pipeline

            device = (
                0
                if isinstance(config.device, str) and config.device.startswith("cuda")
                else (-1 if config.device == "cpu" else config.device)
            )
            self.generator = pipeline(
                task="image-to-text",
                model=config.model_name,
                device=device,
            )
        elif self.backend == "openai":
            self.client = self._initialise_openai_client()
        else:
            raise ValueError(f"Unsupported VLM backend: {self.backend}")

    def describe(
        self,
        image: Image.Image,
        prompt: str | None = None,
        num_captions: int | None = None,
    ) -> List[str]:
        if image.mode != "RGB":
            image = image.convert("RGB")

        prompt_text = (prompt or self.config.prompt or "").strip()
        count = max(1, num_captions or self.config.num_captions)

        if self.backend == "transformers":
            return self._describe_transformers(image, prompt_text, count)
        if self.backend == "openai":
            return self._describe_openai(image, prompt_text, count)
        raise RuntimeError(f"Unsupported VLM backend: {self.backend}")

    @staticmethod
    def _strip_prompt(caption: str, prompt_text: str | None) -> str:
        if not caption:
            return ""
        if prompt_text:
            normalized_prompt = prompt_text.strip().lower()
            normalized_caption = caption.lower()
            if normalized_prompt and normalized_caption.startswith(normalized_prompt):
                trimmed = caption[len(prompt_text):].lstrip(" :,.\n")
                return trimmed.strip()
        return caption.strip()

    def _describe_transformers(
        self, image: Image.Image, prompt_text: str, count: int
    ) -> List[str]:
        assert self.generator is not None
        captions: List[str] = []
        for _ in range(count):
            generator_kwargs = {"max_new_tokens": self.config.max_length}
            if prompt_text:
                generator_kwargs["prompt"] = prompt_text
            try:
                outputs = self.generator(image, **generator_kwargs)
            except TypeError:
                generator_kwargs.pop("prompt", None)
                outputs = self.generator(image, **generator_kwargs)
            if isinstance(outputs, list):
                entry = outputs[0] if outputs else {}
            else:
                entry = outputs
            caption = entry.get("generated_text") or entry.get("caption")
            if caption:
                cleaned = self._strip_prompt(caption.strip(), prompt_text)
                if cleaned and cleaned not in captions:
                    captions.append(cleaned)
            if len(captions) >= count:
                break
        if not captions and prompt_text:
            return self._describe_transformers(image, "", count)
        return captions

    def _describe_openai(
        self, image: Image.Image, prompt_text: str, count: int
    ) -> List[str]:
        if self.client is None:
            raise RuntimeError("OpenAI client is not initialised")

        system_prompt = (self.config.system_prompt or "").strip()
        instruction = (
            prompt_text
            if prompt_text
            else "List short, comma-separated phrases capturing the main visual details of this sneaker."
        )
        data_url = self._image_to_data_url(image)

        captions: List[str] = []
        for _ in range(count):
            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": instruction},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                }
            )
            try:
                response = self.client.chat.completions.create(
                    model=self.config.model_name,
                    messages=messages,
                    max_tokens=self.config.max_length,
                    temperature=self.config.temperature,
                )
            except Exception as exc:  # pragma: no cover - network errors
                raise RuntimeError(f"OpenAI chat completion failed: {exc}") from exc
            choice = response.choices[0] if response.choices else None
            text = (choice.message.content or "").strip() if choice else ""
            if not text:
                continue
            cleaned = text.replace("\n", " ").strip()
            if cleaned and cleaned not in captions:
                captions.append(cleaned)
            if len(captions) >= count:
                break
        return captions

    def canonicalize_details(self, details: List[str]) -> List[str]:
        if not details:
            return []
        if not getattr(self.config, "detail_normalization_enabled", False):
            return details
        if self.backend != "openai" or self.client is None:
            return details

        model = (
            self.config.detail_normalization_model
            if getattr(self.config, "detail_normalization_model", None)
            else self.config.model_name
        )
        prompt = (self.config.detail_normalization_prompt or "").strip()
        if not prompt:
            return details
        joined = ", ".join(detail.strip() for detail in details if detail.strip())
        if not joined:
            return []
        messages = [{"role": "user", "content": prompt + "\nDetails: " + joined}]
        try:
            response = self.client.chat.completions.create(
                model=model,
                messages=messages,
                max_tokens=self.config.max_length,
                temperature=getattr(
                    self.config, "detail_normalization_temperature", 0.0
                ),
            )
        except Exception as exc:  # pragma: no cover - network errors
            raise RuntimeError(f"OpenAI detail normalisation failed: {exc}") from exc
        choice = response.choices[0] if response.choices else None
        text = (choice.message.content or "").strip() if choice else ""
        if not text:
            return details
        normalized = [part.strip() for part in text.split(",") if part.strip()]
        if not normalized:
            return details
        # Ensure uniqueness while preserving order.
        seen = set()
        result: List[str] = []
        for token in normalized:
            if token not in seen:
                seen.add(token)
                result.append(token)
        return result

    def _initialise_openai_client(self):
        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError(
                "openai package is required for backend='openai'. Install 'openai' first."
            ) from exc
        api_key_env = (self.config.api_key_env or "").strip()
        if not api_key_env:
            raise RuntimeError(
                "api_key_env must be provided in VLMSettings when backend='openai'."
            )
        api_key = os.getenv(api_key_env)
        if not api_key:
            raise RuntimeError(
                f"Environment variable '{api_key_env}' is not set; cannot authenticate OpenAI client."
            )
        return OpenAI(api_key=api_key)

    @staticmethod
    def _image_to_data_url(image: Image.Image) -> str:
        buffer = BytesIO()
        image.save(buffer, format="PNG")
        encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
        return f"data:image/png;base64,{encoded}"


__all__ = ["VisionLanguageAnnotator"]
