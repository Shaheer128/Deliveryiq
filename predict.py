"""Load the saved pipeline, validate orders, and score them.

Run (after train.py): python predict.py
"""

import logging
from pathlib import Path

import joblib
import pandas as pd
from pydantic import BaseModel, Field, ValidationError

from pipeline import MODEL_FEATURES, SAFE_FEATURES, add_domain_features

ROOT = Path(__file__).resolve().parent
ARTIFACT_PATH = ROOT / "artifacts" / "deliveryiq_v1.joblib"
NEW_ORDERS_PATH = ROOT / "data" / "new_orders.csv"

log = logging.getLogger("deliveryiq")


class OrderInput(BaseModel):
    """Schema enforced before any order reaches the ML pipeline."""
    distance_km: float = Field(..., gt=0, le=50)
    item_count: int = Field(..., ge=1, le=50)
    estimated_prep_mins: float = Field(..., ge=1, le=120)
    is_rainy: int = Field(..., ge=0, le=1)
    is_peak_hour: int = Field(..., ge=0, le=1)


def score_order(raw_order: dict, threshold: float = 0.35, model=None) -> dict:
    """Validate one order and return its late probability and warning flag."""
    valid = OrderInput(**raw_order)
    pipe = model if model is not None else joblib.load(ARTIFACT_PATH)
    row_df = add_domain_features(pd.DataFrame([valid.model_dump()]))
    prob_late = float(pipe.predict_proba(row_df[MODEL_FEATURES])[0, 1])
    return {"prob_late": round(prob_late, 3), "warn_late": prob_late >= threshold}


def score_frame(df: pd.DataFrame, threshold: float = 0.35, model=None) -> pd.DataFrame:
    """Score every row; log and mark invalid rows instead of crashing."""
    missing = [c for c in SAFE_FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing columns: {', '.join(missing)}")
    pipe = model if model is not None else joblib.load(ARTIFACT_PATH)
    results = []
    for idx, row in df.iterrows():
        try:
            scored = score_order(row.to_dict(), threshold=threshold, model=pipe)
            results.append({**row.to_dict(), **scored, "status": "OK"})
        except ValidationError as err:
            first = err.errors()[0]
            reason = f"{first['loc'][0]}: {first['msg']}"
            log.warning("Rejected row %s (%s)", idx, reason)
            results.append({**row.to_dict(), "prob_late": None, "warn_late": None,
                            "status": f"REJECTED: {reason}"})
    return pd.DataFrame(results)


def score_csv(csv_path: Path, threshold: float = 0.35) -> pd.DataFrame:
    """Batch-score a CSV file."""
    return score_frame(pd.read_csv(csv_path), threshold=threshold)


if __name__ == "__main__":
    if not ARTIFACT_PATH.exists():
        raise FileNotFoundError("Run `python train.py` first.")
    print("=== Batch Inference Results (data/new_orders.csv) ===")
    print(score_csv(NEW_ORDERS_PATH).to_string(index=False))