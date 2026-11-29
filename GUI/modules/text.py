"""Text sentiment preprocessing, validation, inference, and Streamlit UI."""

from __future__ import annotations

import logging
import re
from typing import Any

import streamlit as st

from modules.model_loader import ModelLoadError, load_text_model

logger = logging.getLogger(__name__)

KEEP_NEGATIONS: frozenset[str] = frozenset({"not", "nor", "no"})

# Exact 179-word NLTK English stopwords corpus so text cleaning works offline and identically
# to part_c_text_colab.ipynb even when NLTK corpora are not downloaded locally.
_NLTK_ENGLISH_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "about", "above", "after", "again", "against", "ain", "all", "am", "an",
        "and", "any", "are", "aren", "aren't", "as", "at", "be", "because", "been",
        "before", "being", "below", "between", "both", "but", "by", "can", "couldn",
        "couldn't", "d", "did", "didn", "didn't", "do", "does", "doesn", "doesn't",
        "doing", "don", "don't", "down", "during", "each", "few", "for", "from",
        "further", "had", "hadn", "hadn't", "has", "hasn", "hasn't", "have", "haven",
        "haven't", "having", "he", "he'd", "he'll", "her", "here", "hers", "herself",
        "he's", "him", "himself", "his", "how", "i", "i'd", "if", "i'll", "i'm", "in",
        "into", "is", "isn", "isn't", "it", "it'd", "it'll", "it's", "its", "itself",
        "i've", "just", "ll", "m", "ma", "me", "mightn", "mightn't", "more", "most",
        "mustn", "mustn't", "my", "myself", "needn", "needn't", "no", "nor", "not",
        "now", "o", "of", "off", "on", "once", "only", "or", "other", "our", "ours",
        "ourselves", "out", "over", "own", "re", "s", "same", "shan", "shan't", "she",
        "she'd", "she'll", "she's", "should", "shouldn", "shouldn't", "should've",
        "so", "some", "such", "t", "than", "that", "that'll", "the", "their", "theirs",
        "them", "themselves", "then", "there", "these", "they", "they'd", "they'll",
        "they're", "they've", "this", "those", "through", "to", "too", "under", "until",
        "up", "ve", "very", "was", "wasn", "wasn't", "we", "we'd", "we'll", "we're",
        "were", "weren", "weren't", "we've", "what", "when", "where", "which", "while",
        "who", "whom", "why", "will", "with", "won", "won't", "wouldn", "wouldn't",
        "y", "you", "you'd", "you'll", "your", "you're", "yours", "yourself",
        "yourselves", "you've",
    }
)


def _get_stopwords() -> frozenset[str]:
    """Return NLTK English stopwords (minus negations), using local corpus if available."""
    try:
        from nltk.corpus import stopwords  # type: ignore

        words = frozenset(stopwords.words("english"))
        return words - KEEP_NEGATIONS
    except Exception:
        return _NLTK_ENGLISH_STOPWORDS - KEEP_NEGATIONS


STOP_WORDS: frozenset[str] = _get_stopwords()

TEXT_MODELS: dict[str, str] = {
    "best_model": "Logistic Regression",
    "svm_model": "Linear SVM",
}


def clean_review(review: str) -> str:
    """Apply the exact IMDB text preprocessing pipeline from part_c_text_colab.ipynb."""
    text = re.sub(r"<.*?>", " ", review)
    text = text.lower()
    text = (
        text.replace("won't", "will not")
        .replace("can't", "can not")
        .replace("n't", " not")
    )
    text = re.sub(r"[^a-z ]", " ", text)
    words = text.split()
    return " ".join(w for w in words if w not in STOP_WORDS)


def predict_sentiment(review_text: str, model_key: str = "best_model") -> dict[str, Any]:
    """Validate text input, preprocess, vectorize with TF-IDF, and predict sentiment."""
    if not isinstance(review_text, str) or not review_text.strip():
        raise ValueError("Please enter a non-empty movie review before running prediction.")

    cleaned_text = clean_review(review_text)
    if not cleaned_text:
        raise ValueError(
            "After removing HTML tags, punctuation, numbers, and stopwords, no alphabetical "
            "words remain. Please enter a review with descriptive English text."
        )

    bundle = load_text_model()
    vectorizer = bundle["tfidf_vectorizer"]
    class_names = list(bundle["class_names"])

    if model_key not in ("best_model", "svm_model"):
        raise ValueError(f"Unsupported text model selection: {model_key}")
    estimator = bundle[model_key]

    features = vectorizer.transform([cleaned_text])
    matched_terms = int(features.nnz)
    pred_idx = int(estimator.predict(features)[0])
    predicted_label = class_names[pred_idx] if 0 <= pred_idx < len(class_names) else str(pred_idx)

    probabilities: dict[str, float] | None = None
    confidence: float | None = None
    decision_score: float | None = None

    if hasattr(estimator, "predict_proba"):
        probs = estimator.predict_proba(features)[0]
        probabilities = {str(cls): float(prob) for cls, prob in zip(class_names, probs)}
        confidence = float(probs[pred_idx])
    elif hasattr(estimator, "decision_function"):
        decision_score = float(estimator.decision_function(features)[0])

    return {
        "predicted_label": predicted_label,
        "predicted_index": pred_idx,
        "probabilities": probabilities,
        "confidence": confidence,
        "decision_score": decision_score,
        "cleaned_text": cleaned_text,
        "matched_tfidf_terms": matched_terms,
        "model_key": model_key,
    }


def _set_sample_review(text: str) -> None:
    st.session_state["text_review_input"] = text


def render_text_section() -> None:
    """Render the Text Sentiment Classification interface inside Streamlit."""
    st.subheader("IMDB Sentiment Analysis")

    try:
        model_key = st.selectbox(
            "Classifier",
            options=list(TEXT_MODELS.keys()),
            format_func=lambda k: TEXT_MODELS[k],
            key="text_model_choice",
        )
        load_text_model()
    except ModelLoadError as exc:
        st.error(str(exc))
        return

    sample_col1, sample_col2, sample_col3, _ = st.columns([1.2, 1.2, 0.8, 1.8])
    with sample_col1:
        st.button(
            "Load Positive Sample",
            on_click=_set_sample_review,
            args=(
                "The film itself is absolutely brilliant, layered in depth with great acting "
                "and sharp pacing from start to finish.",
            ),
            use_container_width=True,
        )
    with sample_col2:
        st.button(
            "Load Negative Sample",
            on_click=_set_sample_review,
            args=(
                "This movie wasn't good at all. The script felt lifeless, the pacing dragged, "
                "and I wouldn't recommend wasting two hours on it.",
            ),
            use_container_width=True,
        )
    with sample_col3:
        st.button(
            "Clear",
            on_click=_set_sample_review,
            args=("",),
            use_container_width=True,
        )

    review_text = st.text_area(
        "Movie Review Text",
        height=180,
        placeholder="Enter or paste an English movie review here...",
        key="text_review_input",
    )

    predict_clicked = st.button("Classify Sentiment", type="primary")
    if not predict_clicked:
        return

    try:
        result = predict_sentiment(review_text, model_key=model_key)
    except ValueError as exc:
        st.warning(str(exc))
        return
    except ModelLoadError as exc:
        st.error(str(exc))
        return
    except Exception:
        logger.exception("Text sentiment prediction failed")
        st.error("Sentiment classification failed due to an unexpected model error.")
        return

    st.markdown(
        f"""
        <div class="result-card">
            <div class="result-label">Predicted Sentiment</div>
            <div class="result-value">{result["predicted_label"]}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )