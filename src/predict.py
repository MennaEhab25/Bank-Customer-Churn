"""Prediction helpers used by the Streamlit app and the REST API.

Loads the saved models from models/ and never retrains.  Input columns may
arrive in any order and may contain extra columns; only the ten documented
raw columns are used.  Missing numeric/categorical values are left for the
saved preprocessing pipelines to impute, while non-numeric text, infinite
values, out-of-range values, and unknown categories return clear errors.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from common import RAW_COLUMNS, make_features

BASE = Path(__file__).resolve().parent.parent
MODELS = BASE / "models"

REGRESSION_MODELS = {
    "Linear Regression": "regression_linear.joblib",
    "Decision Tree": "regression_model.joblib",
    "AdaBoost": "regression_adaboost.joblib",
}
CLASSIFICATION_MODELS = {
    "Logistic Regression": "classification_logistic.joblib",
    "Decision Tree": "classification_model.joblib",
    "AdaBoost": "classification_adaboost.joblib",
}
NUMERIC_COLUMNS = [
    "CreditScore", "Age", "Tenure", "Balance", "NumOfProducts",
    "HasCrCard", "IsActiveMember", "EstimatedSalary",
]
# Updated from reports/threshold_summary.json after validation-based tuning.
DEFAULT_THRESHOLD = 0.45

_cache = {}


def _load(name):
    if name not in _cache:
        _cache[name] = joblib.load(MODELS / name)
    return _cache[name]


def _clean(df):
    """Return only the raw columns, in training order, with numeric types."""
    data = df.loc[:, RAW_COLUMNS].copy()
    for col in NUMERIC_COLUMNS:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    for col in ("Geography", "Gender"):
        values = data[col].astype(object)
        values = values.map(lambda value: value.strip() if isinstance(value, str) else value)
        values = values.replace({"": np.nan, "<NA>": np.nan, "nan": np.nan, "None": np.nan})
        data[col] = values
    return data


def validate(df):
    """Check user input. Return a list of error messages (empty = OK)."""
    if not isinstance(df, pd.DataFrame):
        return ["Input must be a table with the required columns."]
    if df.empty:
        return ["Input contains no customer rows."]
    duplicated = sorted(set(df.columns[df.columns.duplicated()].astype(str)))
    if duplicated:
        return [f"Duplicate columns are not supported: {duplicated}"]
    missing = [col for col in RAW_COLUMNS if col not in df.columns]
    if missing:
        return [f"Missing column: {col}" for col in missing]

    errors = []
    # Text that cannot be read as a number is an error, not a silent NaN.
    for col in NUMERIC_COLUMNS:
        original = df[col]
        converted = pd.to_numeric(original, errors="coerce")
        invalid = original.notna() & converted.isna()
        # Empty strings are treated as missing and imputed by the pipeline.
        invalid &= original.astype("string").str.strip().fillna("") != ""
        if invalid.any():
            examples = sorted(set(original[invalid].astype(str)))[:3]
            errors.append(f"{col} must be numeric (invalid values: {examples}).")
        finite = converted.dropna()
        if not np.isfinite(finite).all():
            errors.append(f"{col} must contain finite values.")

    data = _clean(df)
    ranges = {
        "Age": (18, 100),
        "CreditScore": (300, 850),
        "Tenure": (0, 10),
        "NumOfProducts": (1, 4),
        "Balance": (0, None),
        "EstimatedSalary": (0, None),
    }
    for col, (low, high) in ranges.items():
        values = data[col].dropna()
        if (values < low).any() or (high is not None and (values > high).any()):
            if high is None:
                errors.append(f"{col} must not be negative.")
            else:
                errors.append(f"{col} must be between {low} and {high}.")
    for col in ("HasCrCard", "IsActiveMember"):
        if not set(data[col].dropna().unique()) <= {0, 1}:
            errors.append(f"{col} must be 0 or 1.")
    unknown_geo = set(data["Geography"].dropna().unique()) - {"France", "Germany", "Spain"}
    if unknown_geo:
        errors.append(
            f"Unknown Geography values: {sorted(unknown_geo)} "
            "(use France, Germany or Spain).")
    unknown_gen = set(data["Gender"].dropna().unique()) - {"Male", "Female"}
    if unknown_gen:
        errors.append(
            f"Unknown Gender values: {sorted(unknown_gen)} (use Male or Female).")
    return errors


def predict(df, reg_name="AdaBoost", clf_name="AdaBoost", threshold=DEFAULT_THRESHOLD):
    """Predict Balance, churn label + probability, and cluster for new rows."""
    if reg_name not in REGRESSION_MODELS:
        raise ValueError(f"Unknown regression model: {reg_name}")
    if clf_name not in CLASSIFICATION_MODELS:
        raise ValueError(f"Unknown classification model: {clf_name}")
    if not 0 <= float(threshold) <= 1:
        raise ValueError("threshold must be between 0 and 1")

    clean = _clean(df)
    data = make_features(clean)
    reg = _load(REGRESSION_MODELS[reg_name])
    clf = _load(CLASSIFICATION_MODELS[clf_name])
    cluster_model = _load("clustering_model.joblib")

    out = clean.copy()
    # A bank balance cannot be negative; clip linear-model extrapolation.
    out["predicted_balance"] = np.maximum(reg.predict(data), 0).round(2)
    out["churn_probability"] = clf.predict_proba(data)[:, 1].round(4)
    out["predicted_churn"] = (out["churn_probability"] >= threshold).astype(int)
    out["churn_label"] = out["predicted_churn"].map({1: "Will leave", 0: "Will stay"})

    # Clustering uses only customer-profile columns (no targets).
    cluster_cols = [
        "CreditScore", "Age", "Tenure", "NumOfProducts", "HasCrCard",
        "IsActiveMember", "EstimatedSalary", "Geography", "Gender",
    ]
    out["cluster"] = cluster_model.predict(data[cluster_cols])
    return out
