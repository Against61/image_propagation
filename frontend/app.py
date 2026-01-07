from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path
from typing import Any, List
from uuid import uuid4
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image, ImageDraw
import streamlit as st

import importlib

from image_propagation.config import PipelineSettings

PIPELINE_CACHE_VERSION = "viz-v2"

if TYPE_CHECKING:
    from image_propagation.pipeline import AuthenticityPipeline


@st.cache_resource
def load_pipeline(
    config_path: str | None = None, _cache_version: str = PIPELINE_CACHE_VERSION
):
    pipeline_module = importlib.import_module("image_propagation.pipeline")
    pipeline_module = importlib.reload(pipeline_module)
    settings = PipelineSettings()
    if config_path:
        configuration = Path(config_path).expanduser()
        if configuration.exists():
            with open(configuration, "r", encoding="utf-8") as fp:
                data = json.load(fp)
            settings = PipelineSettings.model_validate(data)
    return pipeline_module.AuthenticityPipeline(settings)


def _safe_filename(name: str, suffix: str) -> str:
    base = (
        "".join(ch if ch.isalnum() else "_" for ch in name.lower()).strip("_")
        or "image"
    )
    return f"{base[:40]}_{uuid4().hex[:8]}{suffix}"


def _clear_reference_storage(pipeline: AuthenticityPipeline) -> None:
    reference_dir = pipeline.config.dataset.reference_root
    if reference_dir.exists():
        shutil.rmtree(reference_dir)
    reference_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = pipeline.config.dataset.metadata_path
    if metadata_path and metadata_path.exists():
        metadata_path.unlink()
    pipeline.metadata_table.clear()
    pipeline.library.items.clear()


def _save_reference_items(
    pipeline: AuthenticityPipeline, files: List["UploadedFile"]
) -> List[str]:
    reference_dir = pipeline.config.dataset.reference_root
    reference_dir.mkdir(parents=True, exist_ok=True)
    saved: List[str] = []
    for uploaded in files:
        suffix = Path(uploaded.name).suffix.lower()
        if suffix not in {".png", ".jpg", ".jpeg"}:
            continue
        safe_name = _safe_filename(Path(uploaded.name).stem, suffix)
        destination = reference_dir / safe_name
        with destination.open("wb") as output:
            output.write(uploaded.getbuffer())
        saved.append(safe_name)
    return saved


def _capture_reference_summaries(
    pipeline: AuthenticityPipeline,
) -> List[dict[str, Any]]:
    return pipeline.list_reference_items()


def _apply_mask_overlay(
    image_array: np.ndarray | None, mask: np.ndarray | None, color=(255, 64, 64)
):
    if image_array is None or mask is None:
        return None
    base = image_array.astype(np.float32)
    height, width = base.shape[:2]
    mask_array = np.asarray(mask, dtype=bool)
    if mask_array.shape[:2] != (height, width):
        mask_img = Image.fromarray(mask_array.astype(np.uint8) * 255).resize(
            (width, height), Image.NEAREST
        )
        mask_array = np.array(mask_img) > 0
    if not mask_array.any():
        return Image.fromarray(image_array.astype(np.uint8))
    color_arr = np.array(color, dtype=np.float32)
    alpha = 0.5
    blended = base.copy()
    blended[mask_array] = blended[mask_array] * (1 - alpha) + color_arr * alpha
    return Image.fromarray(blended.astype(np.uint8))


def _prepare_segment_overlays(verdict, top_n: int = 3):
    if verdict.segment_matches is None or not verdict.segment_matches:
        return []
    if verdict.query_image is None or verdict.reference_image is None:
        return []
    overlays = []
    matches = sorted(verdict.segment_matches, key=lambda m: m.score, reverse=True)
    query_array = verdict.query_image
    reference_array = verdict.reference_image
    for match in matches[:top_n]:
        query_img = _apply_mask_overlay(query_array, match.query_mask, (255, 64, 64))
        reference_img = _apply_mask_overlay(
            reference_array, match.reference_mask, (64, 128, 255)
        )
        if query_img is None or reference_img is None:
            continue
        overlays.append(
            {
                "query_image": query_img,
                "reference_image": reference_img,
                "score": match.score,
                "detail_text": match.detail_text,
                "query_detail_score": match.detail_query_score,
                "reference_detail_score": match.detail_reference_score,
                "clip_score": match.clip_score,
                "visual_score": match.visual_score,
            }
        )
    return overlays


def handle_reference_upload(pipeline: "AuthenticityPipeline") -> None:
    st.subheader("Эталонная коллекция")
    state = st.session_state
    reference_ready = state.get("references_uploaded", False)

    if not reference_ready:
        uploaded_refs = st.file_uploader(
            "Загрузите эталонные изображения (один набор на сессию)",
            type=["png", "jpg", "jpeg"],
            accept_multiple_files=True,
            key="reference_uploader",
        )
        action = st.button("Построить эталонную библиотеку", disabled=not uploaded_refs)
        if action:
            if not uploaded_refs:
                st.warning("Сначала выберите изображения.")
                return
            with st.spinner("Формируем эталонную библиотеку..."):
                _clear_reference_storage(pipeline)
                saved = _save_reference_items(pipeline, list(uploaded_refs))
                if not saved:
                    st.warning("Не найдено подходящих файлов (PNG/JPG).")
                    return
                pipeline.prepare_reference_library(force_rebuild=True)
                state.references_uploaded = True
                state.reference_items = _capture_reference_summaries(pipeline)
            st.success(f"Загружено {len(saved)} эталонных изображений.")
    else:
        st.success("Эталонный набор готов к использованию.")
        references = state.get("reference_items", [])
        if references and "id" not in references[0]:
            references = pipeline.list_reference_items()
            state.reference_items = references
        if not references:
            references = pipeline.list_reference_items()
            state.reference_items = references
        for info in references:
            name = Path(info["path"]).name
            captions = info.get("captions") or []
            with st.expander(name, expanded=False):
                st.caption(
                    "Текущие детали: "
                    + (", ".join(captions) if captions else "—")
                )
                with st.form(key=f"ref_form_{info['id']}"):
                    default_text = ", ".join(captions)
                    details_text = st.text_area(
                        "Измените перечень деталей (через запятую)",
                        value=default_text,
                        height=80,
                    )
                    submitted = st.form_submit_button("Сохранить детали")
                    if submitted:
                        normalized = details_text.replace("\n", ",").replace(";", ",")
                        details = [
                            part.strip()
                            for part in normalized.split(",")
                            if part.strip()
                        ]
                        pipeline.update_reference_details(info["id"], details)
                        st.success("Детали обновлены.")
                        state.reference_items = pipeline.list_reference_items()
                        st.rerun()
        if st.button("Сбросить эталонный набор"):
            _clear_reference_storage(pipeline)
            state.references_uploaded = False
            state.reference_items = []
            st.rerun()


def handle_query_analysis(pipeline: "AuthenticityPipeline") -> None:
    st.subheader("Проверка изображения")
    if not st.session_state.get("references_uploaded"):
        st.info("Сначала загрузите эталонный набор.")
        return

    query_file = st.file_uploader(
        "Загрузите изображение для проверки",
        type=["png", "jpg", "jpeg"],
        key="query_uploader",
    )
    if not query_file:
        return

    image_bytes = query_file.getvalue()
    st.image(image_bytes, caption="Загруженное изображение", use_container_width=True)

    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        tmp.write(image_bytes)
        tmp_path = Path(tmp.name)

    try:
        with st.spinner("Вычисляем признаки и выполняем сопоставление..."):
            verdict = pipeline.score_image(tmp_path)
    finally:
        tmp_path.unlink(missing_ok=True)

    query_desc = verdict.query_descriptors or []
    st.write(
        "**Текстовые признаки запроса:** "
        + (", ".join(query_desc) if query_desc else "—")
    )

    reference_desc = verdict.reference_descriptors or []
    st.write(
        "**Признаки лучшего эталона:** "
        + (", ".join(reference_desc) if reference_desc else "—")
    )

    st.metric("Скоринг оригинальности", f"{verdict.score:.3f}")
    st.write(f"Порог: {verdict.threshold:.2f}")
    st.write("Решение: ", "✅ Оригинал" if verdict.is_genuine else "⚠️ Подозрение")

    st.write("Компоненты скоринга")
    st.json(
        {
            "global_similarity": verdict.components.global_similarity,
            "segment_similarity": verdict.components.segment_similarity,
            "metadata_text_similarity": verdict.components.metadata_similarity,
            "novelty_penalty": verdict.components.novelty_penalty,
        }
    )
    if (
        verdict.segment_clip_similarity is not None
        or verdict.segment_visual_similarity is not None
    ):
        clip_text = (
            f"{verdict.segment_clip_similarity:.2f}"
            if verdict.segment_clip_similarity is not None
            else "—"
        )
        visual_text = (
            f"{verdict.segment_visual_similarity:.2f}"
            if verdict.segment_visual_similarity is not None
            else "—"
        )
        st.caption(f"Средние сходства сегментов — CLIP: {clip_text}, визуальное: {visual_text}.")

    st.subheader("Сегментные совпадения")
    segment_views = _prepare_segment_overlays(verdict, top_n=3)
    if segment_views:
        for idx, view in enumerate(segment_views, start=1):
            cols = st.columns(2)
            detail_text = view.get("detail_text") or "—"
            query_detail_score = view.get("query_detail_score")
            reference_detail_score = view.get("reference_detail_score")
            cols[0].image(
                view["query_image"],
                caption=f"Запрос сегмент {idx} (score {view['score']:.2f})",
                use_container_width=True,
            )
            cols[1].image(
                view["reference_image"],
                caption=f"Эталон сегмент {idx}",
                use_container_width=True,
            )
            q_score_text = (
                f"{query_detail_score:.2f}" if isinstance(query_detail_score, (int, float)) else "—"
            )
            r_score_text = (
                f"{reference_detail_score:.2f}" if isinstance(reference_detail_score, (int, float)) else "—"
            )
            cols[0].caption(f"Деталь: {detail_text} (assign {q_score_text})")
            cols[1].caption(f"Деталь: {detail_text} (assign {r_score_text})")
            metrics = []
            clip_score = view.get("clip_score")
            visual_score = view.get("visual_score")
            if clip_score is not None:
                metrics.append(f"CLIP {clip_score:.2f}")
            if visual_score is not None:
                metrics.append(f"DINO {visual_score:.2f}")
            detail_line = f"Совпадающая деталь: {detail_text}."
            if metrics:
                detail_line += " (" + ", ".join(metrics) + ")"
            st.caption(detail_line)
    else:
        st.info("Сегментных совпадений нет.")

    if verdict.top_match:
        st.info(
            f"Лучший эталон: {verdict.top_match.metadata.get('path')} (score {verdict.top_match.score:.3f})"
        )

    st.write("Обоснование")
    st.info(verdict.explanation)


def main() -> None:
    st.set_page_config(page_title="Image Propagation Prototype", layout="wide")
    st.title("Проверка оригинальности кроссовок")

    config_path = st.sidebar.text_input(
        "Конфигурация", value="configs/default_pipeline.json"
    )
    pipeline = load_pipeline(config_path, _cache_version=PIPELINE_CACHE_VERSION)

    handle_reference_upload(pipeline)
    handle_query_analysis(pipeline)


if __name__ == "__main__":
    main()
