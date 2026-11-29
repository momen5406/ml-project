"""Centralized model loading and path resolution for the unified ML GUI."""

from __future__ import annotations

import logging
import warnings
from pathlib import Path
from typing import Any

import joblib
import streamlit as st
from sklearn.exceptions import InconsistentVersionWarning

logger = logging.getLogger(__name__)

# GUI/modules/model_loader.py -> parents[0]=modules, parents[1]=GUI, parents[2]=PROJECT_ROOT
PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATHS: dict[str, Path] = {
    "numerical_lr": PROJECT_ROOT / "part_a_numerical" / "notebooks" / "models" / "linear_regression_model.pkl",
    "numerical_knn": PROJECT_ROOT / "part_a_numerical" / "notebooks" / "models" / "knn_model.pkl",
    "text": PROJECT_ROOT / "part_c_text" / "notebooks" / "models" / "imdb_sentiment_pipeline.pkl",
    "image": PROJECT_ROOT / "part_b_image" / "notebooks" / "Models" / "fruits_360_best_pipeline.pkl",
}


class ModelLoadError(Exception):
    """Raised when a saved model artifact is missing, invalid, or cannot be loaded."""


def _load_joblib_bundle(path: Path, required_keys: tuple[str, ...], display_name: str) -> dict[str, Any]:
    """Load and validate a joblib-serialized model bundle from disk."""
    if not path.is_file():
        logger.error("%s artifact not found at %s", display_name, path)
        raise ModelLoadError(
            f"{display_name} model file was not found at the expected location: {path}"
        )

    try:
        with warnings.catch_warnings(record=True) as caught_warnings:
            warnings.simplefilter("always", InconsistentVersionWarning)
            bundle = joblib.load(path)
        for warning_item in caught_warnings:
            logger.warning("%s load warning: %s", display_name, warning_item.message)
    except Exception as exc:
        logger.exception("Failed to deserialize %s from %s", display_name, path)
        raise ModelLoadError(
            f"Unable to load {display_name} from disk. Check scikit-learn compatibility and file integrity."
        ) from exc

    if not isinstance(bundle, dict):
        logger.error("%s bundle at %s is %s, expected dict", display_name, path, type(bundle))
        raise ModelLoadError(f"Loaded {display_name} artifact has an unexpected format.")

    missing_keys = [key for key in required_keys if key not in bundle]
    if missing_keys:
        logger.error("%s bundle missing keys: %s", display_name, missing_keys)
        raise ModelLoadError(
            f"Loaded {display_name} artifact is incomplete (missing: {', '.join(missing_keys)})."
        )

    return bundle


@st.cache_resource(show_spinner=False)
def load_numerical_model(model_key: str = "linear_regression") -> dict[str, Any]:
    """Load the requested numerical regression bundle ('linear_regression' or 'knn')."""
    if model_key == "linear_regression":
        path = MODEL_PATHS["numerical_lr"]
        name = "Numerical Linear Regression"
    elif model_key == "knn":
        path = MODEL_PATHS["numerical_knn"]
        name = "Numerical KNN Regressor"
    else:
        raise ModelLoadError(f"Unsupported numerical model identifier: {model_key}")

    return _load_joblib_bundle(
        path=path,
        required_keys=("model", "scaler", "target_transform"),
        display_name=name,
    )


@st.cache_resource(show_spinner=False)
def load_text_model() -> dict[str, Any]:
    """Load the saved IMDB sentiment classification bundle."""
    return _load_joblib_bundle(
        path=MODEL_PATHS["text"],
        required_keys=("best_model", "tfidf_vectorizer", "class_names", "lr_model", "svm_model"),
        display_name="Text Sentiment Classifier",
    )


@st.cache_resource(show_spinner=False)
def load_image_model() -> dict[str, Any]:
    """Load the saved Fruits-360 PCA + Logistic Regression image bundle."""
    return _load_joblib_bundle(
        path=MODEL_PATHS["image"],
        required_keys=("best_model", "pca_transformer", "class_names"),
        display_name="Image Fruit Classifier",
    )