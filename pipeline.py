"""Leak-free preprocessing + classifier pipeline."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Raw inputs the user provides
SAFE_FEATURES = ["distance_km", "item_count", "estimated_prep_mins", "is_rainy", "is_peak_hour"]
TARGET_COL = "is_late"

# Columns the model uses (includes the derived feature)
NUMERIC_FEATURES = ["distance_km", "item_count", "estimated_prep_mins", "estimated_total_mins"]
CATEGORICAL_FEATURES = ["is_rainy", "is_peak_hour"]
MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def add_domain_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add a feature built only from checkout-time values (no leakage)."""
    out = df.copy()
    out["estimated_total_mins"] = out["estimated_prep_mins"] + 2 * out["distance_km"]
    return out


def build_pipeline(classifier=None) -> Pipeline:
    """Impute, scale and encode, then classify."""
    if classifier is None:
        classifier = LogisticRegression(max_iter=1000)

    numeric_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(drop="if_binary", handle_unknown="ignore")),
    ])
    preprocessor = ColumnTransformer([
        ("num", numeric_pipe, NUMERIC_FEATURES),
        ("cat", categorical_pipe, CATEGORICAL_FEATURES),
    ])
    return Pipeline([("prep", preprocessor), ("model", classifier)])