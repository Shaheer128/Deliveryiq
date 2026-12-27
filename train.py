"""Split 60/20/20, compare models on validation, and save the winner.

Run: python train.py          (add --test for the final sealed-test report)
"""

import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from pipeline import (CATEGORICAL_FEATURES, MODEL_FEATURES, TARGET_COL,
                      add_domain_features, build_pipeline)

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "delivery_orders.csv"
ARTIFACT_PATH = ROOT / "artifacts" / "deliveryiq_v1.joblib"
THRESHOLD = 0.35


def metrics(y_true, preds) -> dict:
    """Confusion matrix counts plus precision, recall and F1."""
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    return {
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
        "Precision": round(float(precision_score(y_true, preds, zero_division=0)), 2),
        "Recall": round(float(recall_score(y_true, preds, zero_division=0)), 2),
        "F1": round(float(f1_score(y_true, preds, zero_division=0)), 2),
    }


def train_and_save(show_test: bool = False) -> pd.DataFrame:
    """Compare candidate pipelines on validation and save the best one."""
    orders = add_domain_features(pd.read_csv(DATA_PATH))
    X, y = orders[MODEL_FEATURES], orders[TARGET_COL]

    # Split before fitting anything. The test set stays sealed.
    X_pool, X_test, y_pool, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(
        X_pool, y_pool, test_size=0.25, random_state=42, stratify=y_pool)

    candidates = [
        ("DummyClassifier", DummyClassifier(strategy="most_frequent")),
        ("LogisticRegression", LogisticRegression(max_iter=1000)),
        ("DecisionTree(depth=3)", DecisionTreeClassifier(max_depth=3, random_state=42)),
        ("DecisionTree(depth=5)", DecisionTreeClassifier(max_depth=5, random_state=42)),
        ("RandomForest(100)", RandomForestClassifier(n_estimators=100, random_state=42)),
        ("RandomForest(depth=4)", RandomForestClassifier(n_estimators=100, max_depth=4, random_state=42)),
    ]

    rows, fitted = [], {}
    for name, clf in candidates:
        fitted[name] = build_pipeline(clf).fit(X_train, y_train)
        preds = fitted[name].predict_proba(X_val)[:, 1] >= THRESHOLD
        rows.append({"Model": name, **metrics(y_val, preds)})

    scoreboard = pd.DataFrame(rows)
    # Best validation F1, skipping the baseline in row 0
    best_name = scoreboard.loc[scoreboard.iloc[1:]["F1"].idxmax(), "Model"]
    best_pipe = fitted[best_name]
    ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipe, ARTIFACT_PATH)

    print(scoreboard.to_string(index=False))
    print(f"\nSaved {best_name} -> {ARTIFACT_PATH}")

    probs = best_pipe.predict_proba(X_val)[:, 1]
    print("\nCutoff sweep (validation):")
    for cut in (0.2, 0.25, 0.3, 0.35, 0.4, 0.5):
        print(cut, metrics(y_val, probs >= cut))

    if show_test:  # only after model and cutoff are decided
        print("\nSealed test:", metrics(y_test, best_pipe.predict_proba(X_test)[:, 1] >= THRESHOLD))
        val = X_val.assign(actual=y_val, prob=probs.round(3))
        print("\nValidation mistakes:\n", val[(val.prob >= THRESHOLD) != (val.actual == 1)])
        for col in CATEGORICAL_FEATURES:
            for value, group in val.groupby(col):
                print(col, value, "rows", len(group), metrics(group.actual, group.prob >= THRESHOLD))

    return scoreboard


if __name__ == "__main__":
    train_and_save(show_test="--test" in sys.argv)