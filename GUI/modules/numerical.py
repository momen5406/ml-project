"""Numerical model preprocessing, validation, inference, and Streamlit UI."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from modules.model_loader import ModelLoadError, load_numerical_model

logger = logging.getLogger(__name__)

REFERENCE_YEAR = 2026
MIN_YEAR = 1983
MAX_YEAR = 2026
MAX_KM_DRIVEN = 1_000_000

OWNER_MAPPING: dict[str, float] = {
    "Test Drive Car": 0.0,
    "First Owner": 1.0,
    "Second Owner": 2.0,
    "Third Owner": 3.0,
    "Fourth & Above Owner": 4.0,
}

FUEL_OPTIONS: tuple[str, ...] = ("Diesel", "Petrol")
SELLER_TYPE_OPTIONS: tuple[str, ...] = ("Individual", "Dealer", "Trustmark Dealer")
TRANSMISSION_OPTIONS: tuple[str, ...] = ("Manual", "Automatic")

COMMON_BRANDS: tuple[str, ...] = (
    "Audi",
    "BMW",
    "Chevrolet",
    "Datsun",
    "Fiat",
    "Ford",
    "Honda",
    "Hyundai",
    "Jeep",
    "Mahindra",
    "Maruti",
    "Mercedes-Benz",
    "Mitsubishi",
    "Nissan",
    "Renault",
    "Skoda",
    "Tata",
    "Toyota",
    "Volkswagen",
)

PREMIUM_RARE_BRANDS: frozenset[str] = frozenset({"Volvo", "Jaguar", "Land", "Lexus"})

BRAND_OPTIONS: tuple[str, ...] = tuple(
    sorted(
        set(COMMON_BRANDS)
        | set(PREMIUM_RARE_BRANDS)
        | {"Ambassador", "Ashok", "Daewoo", "Force", "Isuzu", "Kia", "MG", "Opel", "Peugeot"}
    )
) + ("Other",)

FEATURE_ORDER: tuple[str, ...] = (
    "km_driven",
    "owner",
    "seats",
    "mileage_kmpl",
    "engine_cc",
    "max_power_bhp",
    "car_age",
    "fuel_Petrol",
    "seller_type_Individual",
    "seller_type_Trustmark Dealer",
    "transmission_Manual",
    "brand_BMW",
    "brand_Chevrolet",
    "brand_Datsun",
    "brand_Fiat",
    "brand_Ford",
    "brand_Honda",
    "brand_Hyundai",
    "brand_Jeep",
    "brand_Mahindra",
    "brand_Maruti",
    "brand_Mercedes-Benz",
    "brand_Mitsubishi",
    "brand_Nissan",
    "brand_Other",
    "brand_Other_Premium",
    "brand_Renault",
    "brand_Skoda",
    "brand_Tata",
    "brand_Toyota",
    "brand_Volkswagen",
)

NUMERICAL_MODELS: dict[str, dict[str, str]] = {
    "linear_regression": {
        "label": "Linear Regression",
        "short_name": "Linear Regression",
    },
    "knn": {
        "label": "KNN Regressor",
        "short_name": "KNN Regressor",
    },
}


def resolve_brand_bucket(brand: str) -> str:
    """Map raw car brand into the exact category bucket used during preprocessing."""
    cleaned = brand.strip()
    if cleaned in COMMON_BRANDS:
        return cleaned
    if cleaned in PREMIUM_RARE_BRANDS or cleaned == "Other_Premium":
        return "Other_Premium"
    return "Other"


def validate_numerical_inputs(inputs: dict[str, Any]) -> list[str]:
    """Validate all required numerical and categorical inputs for car price prediction."""
    errors: list[str] = []

    required_fields = (
        ("year", "Manufacturing Year"),
        ("km_driven", "Kilometers Driven"),
        ("mileage_kmpl", "Mileage (kmpl)"),
        ("engine_cc", "Engine Displacement (cc)"),
        ("max_power_bhp", "Maximum Power (bhp)"),
        ("seats", "Seats"),
        ("fuel", "Fuel Type"),
        ("seller_type", "Seller Type"),
        ("transmission", "Transmission"),
        ("owner", "Ownership History"),
        ("brand", "Brand"),
    )
    for key, label in required_fields:
        value = inputs.get(key)
        if value is None or (isinstance(value, str) and not value.strip()):
            errors.append(f"{label} is required.")

    if errors:
        return errors

    year = inputs["year"]
    km_driven = inputs["km_driven"]
    mileage_kmpl = inputs["mileage_kmpl"]
    engine_cc = inputs["engine_cc"]
    max_power_bhp = inputs["max_power_bhp"]
    seats = inputs["seats"]

    for name, val in (
        ("Manufacturing Year", year),
        ("Kilometers Driven", km_driven),
        ("Mileage (kmpl)", mileage_kmpl),
        ("Engine Displacement (cc)", engine_cc),
        ("Maximum Power (bhp)", max_power_bhp),
        ("Seats", seats),
    ):
        if not isinstance(val, (int, float)) or isinstance(val, bool) or not np.isfinite(val):
            errors.append(f"{name} must be a valid finite number.")

    if errors:
        return errors

    if not (MIN_YEAR <= int(year) <= MAX_YEAR):
        errors.append(f"Manufacturing Year must be between {MIN_YEAR} and {MAX_YEAR}.")
    if km_driven <= 0 or km_driven > MAX_KM_DRIVEN:
        errors.append(f"Kilometers Driven must be between 1 and {MAX_KM_DRIVEN:,}.")
    if mileage_kmpl <= 0 or mileage_kmpl > 60:
        errors.append("Mileage (kmpl) must be greater than 0 and at most 60.0.")
    if engine_cc <= 0 or engine_cc > 8000:
        errors.append("Engine Displacement (cc) must be between 1 and 8,000.")
    if max_power_bhp <= 0 or max_power_bhp > 1500:
        errors.append("Maximum Power (bhp) must be greater than 0 and at most 1,500.")
    if seats < 2 or seats > 14:
        errors.append("Seats must be between 2 and 14.")

    if inputs["fuel"] not in FUEL_OPTIONS:
        errors.append(f"Fuel Type must be one of: {', '.join(FUEL_OPTIONS)}.")
    if inputs["seller_type"] not in SELLER_TYPE_OPTIONS:
        errors.append(f"Seller Type must be one of: {', '.join(SELLER_TYPE_OPTIONS)}.")
    if inputs["transmission"] not in TRANSMISSION_OPTIONS:
        errors.append(f"Transmission must be one of: {', '.join(TRANSMISSION_OPTIONS)}.")
    if inputs["owner"] not in OWNER_MAPPING:
        errors.append(f"Ownership History must be one of: {', '.join(OWNER_MAPPING)}.")

    return errors


def build_feature_dataframe(inputs: dict[str, Any]) -> tuple[pd.DataFrame, str]:
    """Construct a 1-row DataFrame matching the exact 31-feature training schema."""
    row: dict[str, float | int] = {col: 0 for col in FEATURE_ORDER}

    row["km_driven"] = int(inputs["km_driven"])
    row["owner"] = float(OWNER_MAPPING[inputs["owner"]])
    row["seats"] = float(inputs["seats"])
    row["mileage_kmpl"] = float(inputs["mileage_kmpl"])
    row["engine_cc"] = int(inputs["engine_cc"])
    row["max_power_bhp"] = float(inputs["max_power_bhp"])
    row["car_age"] = REFERENCE_YEAR - int(inputs["year"])

    row["fuel_Petrol"] = 1 if inputs["fuel"] == "Petrol" else 0
    row["seller_type_Individual"] = 1 if inputs["seller_type"] == "Individual" else 0
    row["seller_type_Trustmark Dealer"] = 1 if inputs["seller_type"] == "Trustmark Dealer" else 0
    row["transmission_Manual"] = 1 if inputs["transmission"] == "Manual" else 0

    brand_bucket = resolve_brand_bucket(inputs["brand"])
    brand_col = f"brand_{brand_bucket}"
    if brand_col in row:
        row[brand_col] = 1

    feature_df = pd.DataFrame([row], columns=list(FEATURE_ORDER))
    return feature_df, brand_bucket


def predict_car_price(inputs: dict[str, Any], model_key: str = "linear_regression") -> dict[str, Any]:
    """Validate inputs, apply training scaler, and predict selling price in INR."""
    validation_errors = validate_numerical_inputs(inputs)
    if validation_errors:
        raise ValueError(" ".join(validation_errors))

    bundle = load_numerical_model(model_key=model_key)
    feature_df, brand_bucket = build_feature_dataframe(inputs)

    scaler = bundle["scaler"]
    model = bundle["model"]
    target_transform = bundle.get("target_transform", "log1p")

    if hasattr(scaler, "feature_names_in_"):
        expected_cols = list(scaler.feature_names_in_)
        if expected_cols != list(feature_df.columns):
            raise RuntimeError("Feature order mismatch against saved StandardScaler.")

    scaled_features = scaler.transform(feature_df)
    raw_prediction = float(model.predict(scaled_features)[0])

    if target_transform == "log1p":
        predicted_price = float(np.expm1(raw_prediction))
    else:
        predicted_price = raw_prediction

    return {
        "predicted_price": predicted_price,
        "raw_log_prediction": raw_prediction,
        "car_age": int(feature_df["car_age"].iloc[0]),
        "brand_bucket": brand_bucket,
        "model_key": model_key,
        "model_name": NUMERICAL_MODELS[model_key]["short_name"],
        "feature_df": feature_df,
    }


def _apply_sample_car() -> None:
    """Populate form fields with a real record from the Car details v3 dataset."""
    st.session_state["num_brand"] = "Maruti"
    st.session_state["num_year"] = 2014
    st.session_state["num_km_driven"] = 145500
    st.session_state["num_fuel"] = "Diesel"
    st.session_state["num_seller_type"] = "Individual"
    st.session_state["num_transmission"] = "Manual"
    st.session_state["num_owner"] = "First Owner"
    st.session_state["num_seats"] = 5
    st.session_state["num_mileage"] = 23.4
    st.session_state["num_engine"] = 1248
    st.session_state["num_power"] = 74.0


def _clear_car_inputs() -> None:
    """Reset all numerical input fields to empty state."""
    for key in (
        "num_brand",
        "num_year",
        "num_km_driven",
        "num_fuel",
        "num_seller_type",
        "num_transmission",
        "num_owner",
        "num_seats",
        "num_mileage",
        "num_engine",
        "num_power",
    ):
        st.session_state[key] = None


def render_numerical_section() -> None:
    """Render the Numerical Regression interface inside Streamlit."""
    st.subheader("Car Price Prediction")

    try:
        model_key = st.selectbox(
            "Regression Model",
            options=list(NUMERICAL_MODELS.keys()),
            format_func=lambda k: NUMERICAL_MODELS[k]["label"],
            key="num_model_choice",
        )
        load_numerical_model(model_key)
    except ModelLoadError as exc:
        st.error(str(exc))
        return

    action_col1, action_col2, _ = st.columns([1.2, 1.0, 3.8])
    with action_col1:
        st.button("Fill Sample Record", on_click=_apply_sample_car, use_container_width=True)
    with action_col2:
        st.button("Clear Fields", on_click=_clear_car_inputs, use_container_width=True)

    with st.form("numerical_prediction_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            brand = st.selectbox(
                "Brand",
                options=BRAND_OPTIONS,
                index=None,
                placeholder="Select car brand",
                key="num_brand",
            )
            year = st.number_input(
                "Manufacturing Year",
                min_value=MIN_YEAR,
                max_value=MAX_YEAR,
                value=None,
                step=1,
                placeholder="e.g., 2016",
                key="num_year",
            )
            km_driven = st.number_input(
                "Kilometers Driven",
                min_value=1,
                max_value=MAX_KM_DRIVEN,
                value=None,
                step=1000,
                placeholder="e.g., 55000",
                key="num_km_driven",
            )
            seats = st.number_input(
                "Seats",
                min_value=2,
                max_value=14,
                value=None,
                step=1,
                placeholder="e.g., 5",
                key="num_seats",
            )

        with col2:
            fuel = st.selectbox(
                "Fuel Type",
                options=FUEL_OPTIONS,
                index=None,
                placeholder="Select fuel type",
                key="num_fuel",
            )
            transmission = st.selectbox(
                "Transmission",
                options=TRANSMISSION_OPTIONS,
                index=None,
                placeholder="Select transmission",
                key="num_transmission",
            )
            seller_type = st.selectbox(
                "Seller Type",
                options=SELLER_TYPE_OPTIONS,
                index=None,
                placeholder="Select seller type",
                key="num_seller_type",
            )
            owner = st.selectbox(
                "Ownership History",
                options=list(OWNER_MAPPING.keys()),
                index=None,
                placeholder="Select owner count",
                key="num_owner",
            )

        with col3:
            mileage_kmpl = st.number_input(
                "Mileage (kmpl)",
                min_value=0.1,
                max_value=60.0,
                value=None,
                step=0.1,
                format="%.2f",
                placeholder="e.g., 20.50",
                key="num_mileage",
            )
            engine_cc = st.number_input(
                "Engine Displacement (cc)",
                min_value=1,
                max_value=8000,
                value=None,
                step=10,
                placeholder="e.g., 1197",
                key="num_engine",
            )
            max_power_bhp = st.number_input(
                "Maximum Power (bhp)",
                min_value=0.1,
                max_value=1500.0,
                value=None,
                step=1.0,
                format="%.2f",
                placeholder="e.g., 81.86",
                key="num_power",
            )

        submitted = st.form_submit_button("Predict Selling Price", type="primary")

    if not submitted:
        return

    user_inputs = {
        "brand": brand,
        "year": year,
        "km_driven": km_driven,
        "seats": seats,
        "fuel": fuel,
        "transmission": transmission,
        "seller_type": seller_type,
        "owner": owner,
        "mileage_kmpl": mileage_kmpl,
        "engine_cc": engine_cc,
        "max_power_bhp": max_power_bhp,
    }

    validation_errors = validate_numerical_inputs(user_inputs)
    if validation_errors:
        st.warning("Please correct or complete the following fields:\n- " + "\n- ".join(validation_errors))
        return

    try:
        result = predict_car_price(user_inputs, model_key=model_key)
    except ModelLoadError as exc:
        st.error(str(exc))
        return
    except Exception:
        logger.exception("Numerical prediction failed")
        st.error("Prediction failed due to an unexpected model error. Please verify your inputs.")
        return

    st.markdown(
        f"""
        <div class="result-card">
            <div class="result-label">Predicted Selling Price</div>
            <div class="result-value">INR {result['predicted_price']:,.0f}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )