"""Image preprocessing, validation, inference, and Streamlit UI."""

from __future__ import annotations

import html
import io
import logging
from pathlib import Path
from typing import Any

import numpy as np
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

from modules.model_loader import ModelLoadError, load_image_model

logger = logging.getLogger(__name__)

TARGET_IMAGE_SIZE: tuple[int, int] = (64, 64)
EXPECTED_FLATTENED_DIM: int = TARGET_IMAGE_SIZE[0] * TARGET_IMAGE_SIZE[1] * 3
SUPPORTED_EXTENSIONS: tuple[str, ...] = ("jpg", "jpeg", "png", "bmp", "webp")
WHITE_RGBA: tuple[int, int, int, int] = (255, 255, 255, 255)


def validate_image_extension(filename: str) -> None:
    """Validate that an uploaded filename has a supported image extension."""
    suffix = Path(filename).suffix.lower().lstrip(".")
    if suffix not in SUPPORTED_EXTENSIONS:
        allowed = ", ".join(f".{ext}" for ext in SUPPORTED_EXTENSIONS)
        raise ValueError(
            f"Unsupported image format '.{suffix or 'unknown'}'. Allowed formats: {allowed}."
        )


def _to_rgb_white_background(raw_img: Image.Image) -> Image.Image:
    """Apply EXIF orientation and convert image to RGB (compositing transparency onto white)."""
    transposed = ImageOps.exif_transpose(raw_img)
    has_transparency = (
        transposed.mode in ("RGBA", "LA", "PA")
        or (transposed.mode == "P" and "transparency" in transposed.info)
    )
    if has_transparency:
        rgba_img = transposed.convert("RGBA")
        white_bg = Image.new("RGBA", rgba_img.size, WHITE_RGBA)
        return Image.alpha_composite(white_bg, rgba_img).convert("RGB")

    return transposed.convert("RGB")


def _resolve_class_label(raw_label: Any, class_names: list[str]) -> str:
    """Map a classifier class ID to its human-readable class name."""
    if isinstance(raw_label, (int, np.integer)):
        idx = int(raw_label)
        if 0 <= idx < len(class_names):
            return str(class_names[idx])
    return str(raw_label)


def preprocess_image(image_bytes: bytes, filename: str | None = None) -> dict[str, Any]:
    """Decode, validate, resize (64x64 RGB), normalize (/255.0), and flatten an image."""
    if filename:
        validate_image_extension(filename)

    if not image_bytes:
        raise ValueError("The uploaded file is empty.")

    try:
        with Image.open(io.BytesIO(image_bytes)) as raw_img:
            raw_img.load()
            original_size = raw_img.size
            original_mode = raw_img.mode
            original_format = raw_img.format or "Unknown"

            if original_size[0] <= 0 or original_size[1] <= 0:
                raise ValueError("Image dimensions must be positive.")

            rgb_img = _to_rgb_white_background(raw_img)
    except Image.DecompressionBombError as exc:
        logger.warning("Oversized image rejected (%s): %s", filename, exc)
        raise ValueError(
            "The uploaded image is too large to process safely. Please upload a smaller image."
        ) from exc
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        logger.warning("Invalid or corrupted image uploaded (%s): %s", filename, exc)
        raise ValueError(
            "Unable to decode the uploaded file as a valid image. Please upload an uncorrupted image file."
        ) from exc

    resized_img = rgb_img.resize(TARGET_IMAGE_SIZE, Image.Resampling.BILINEAR)
    img_array = np.asarray(resized_img, dtype=np.float64) / 255.0
    flattened = img_array.flatten().reshape(1, -1)

    if flattened.shape != (1, EXPECTED_FLATTENED_DIM):
        raise ValueError(
            f"Unexpected preprocessed shape {flattened.shape}; expected (1, {EXPECTED_FLATTENED_DIM})."
        )

    return {
        "preview_image": rgb_img,
        "model_input_image": resized_img,
        "feature_vector": flattened,
        "original_size": original_size,
        "original_mode": original_mode,
        "original_format": original_format,
    }


def predict_fruit(image_bytes: bytes, filename: str | None = None) -> dict[str, Any]:
    """Preprocess image, project with saved PCA(100), and classify with saved LogisticRegression."""
    preprocessed = preprocess_image(image_bytes=image_bytes, filename=filename)
    bundle = load_image_model()

    pca = bundle["pca_transformer"]
    classifier = bundle["best_model"]
    class_names = [str(name) for name in bundle["class_names"]]

    pca_features = pca.transform(preprocessed["feature_vector"])
    raw_pred = classifier.predict(pca_features)[0]

    classes = list(getattr(classifier, "classes_", range(len(class_names))))
    pred_pos = classes.index(raw_pred) if raw_pred in classes else (int(raw_pred) if isinstance(raw_pred, (int, np.integer)) else -1)
    pred_idx = int(raw_pred) if isinstance(raw_pred, (int, np.integer)) else pred_pos
    predicted_class = _resolve_class_label(raw_pred, class_names)

    probabilities: list[dict[str, Any]] = []
    confidence: float | None = None
    if hasattr(classifier, "predict_proba"):
        probs = classifier.predict_proba(pca_features)[0]
        if 0 <= pred_pos < len(probs):
            confidence = float(probs[pred_pos])
        probabilities = sorted(
            (
                {
                    "Class": _resolve_class_label(cls_id, class_names),
                    "Probability": float(prob),
                }
                for cls_id, prob in zip(classes, probs)
            ),
            key=lambda item: item["Probability"],
            reverse=True,
        )

    return {
        **preprocessed,
        "predicted_class": predicted_class,
        "predicted_index": pred_idx,
        "confidence": confidence,
        "probabilities": probabilities,
        "pca_components": int(pca_features.shape[1]),
    }


def render_image_section() -> None:
    """Render the Fruit Image Classification interface inside Streamlit."""
    st.subheader("Fruits 360 Classification")

    try:
        bundle = load_image_model()
    except ModelLoadError as exc:
        st.error(str(exc))
        return

    supported_classes = ", ".join(str(name) for name in bundle["class_names"])
    st.caption(
        f"Supported classes ({len(bundle['class_names'])}): {supported_classes}. "
        "Trained on Fruits-360 studio images with plain white backgrounds."
    )

    uploaded_file = st.file_uploader(
        "Upload a fruit image",
        type=list(SUPPORTED_EXTENSIONS),
        accept_multiple_files=False,
        help="Supported formats: JPG, JPEG, PNG, BMP, WEBP.",
    )

    if uploaded_file is None:
        return

    image_bytes = uploaded_file.getvalue()

    try:
        result = predict_fruit(image_bytes=image_bytes, filename=uploaded_file.name)
    except ValueError as exc:
        st.warning(str(exc))
        return
    except ModelLoadError as exc:
        st.error(str(exc))
        return
    except Exception:
        logger.exception("Image classification failed")
        st.error("Image classification failed due to an unexpected model error.")
        return

    left_col, right_col = st.columns([1.0, 1.5])

    with left_col:
        st.image(result["preview_image"], width=240)

    with right_col:
        safe_class = html.escape(str(result["predicted_class"]))
        confidence_html = ""
        if result["confidence"] is not None:
            confidence_html = (
                "<div>"
                '<div class="result-label">Confidence</div>'
                f'<div class="result-value">{result["confidence"] * 100:.2f}%</div>'
                "</div>"
            )

        st.markdown(
            f"""
            <div class="result-card">
                <div class="result-pair">
                    <div>
                        <div class="result-label">Predicted Class</div>
                        <div class="result-value">{safe_class}</div>
                    </div>
                    {confidence_html}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )