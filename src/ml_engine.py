"""
ml_engine.py
------------
Real scikit-learn training pipelines for the Machine Learning Training tab.

Two models are trained:
  1. RandomForestClassifier  -> predicts Warranty_Covered (1/0)
  2. RandomForestRegressor   -> predicts Repair_Cost_USD

Both use a genuine 80/20 train/test split and report honest metrics,
including a transparent note when accuracy hovers near chance level.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    r2_score, mean_absolute_error, mean_squared_error, confusion_matrix,
)
from sklearn.preprocessing import LabelEncoder


def _encode_categoricals(df: pd.DataFrame, cols: list[str]) -> tuple[pd.DataFrame, dict]:
    """Label-encode categorical feature columns; return encoded df + fitted encoders."""
    encoded = df.copy()
    encoders = {}
    for col in cols:
        le = LabelEncoder()
        encoded[col] = le.fit_transform(encoded[col].astype(str))
        encoders[col] = le
    return encoded, encoders


def train_classification_model(df: pd.DataFrame, n_estimators: int = 200, max_depth: int | None = None) -> dict:
    """
    Train a RandomForestClassifier to predict Warranty_Covered.
    Returns a result dict with metrics, feature importances, and a confusion matrix —
    or an 'error' key if training could not proceed (e.g. too few rows / one class only).
    """
    try:
        feature_cols_cat = ["Brand", "Product_Category", "Failure_Mode"]
        feature_cols_num = ["Usage_Age_Months", "Repair_Cost_USD", "Customer_Rating"]

        work = df[feature_cols_cat + feature_cols_num + ["Warranty_Covered"]].dropna()
        if len(work) < 20:
            return {"error": "Not enough rows (need at least 20) to train a reliable model."}
        if work["Warranty_Covered"].nunique() < 2:
            return {"error": "Warranty_Status has only one class in this dataset — classification needs both classes present."}

        encoded, _ = _encode_categoricals(work, feature_cols_cat)
        X = encoded[feature_cols_cat + feature_cols_num]
        y = encoded["Warranty_Covered"]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y if y.nunique() > 1 else None
        )

        model = RandomForestClassifier(
            n_estimators=n_estimators, max_depth=max_depth, random_state=42, n_jobs=-1
        )
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        acc = accuracy_score(y_test, preds)
        prec = precision_score(y_test, preds, zero_division=0)
        rec = recall_score(y_test, preds, zero_division=0)
        f1 = f1_score(y_test, preds, zero_division=0)
        cm = confusion_matrix(y_test, preds).tolist()

        importances = dict(zip(X.columns, model.feature_importances_))
        importances = dict(sorted(importances.items(), key=lambda kv: kv[1], reverse=True))

        honesty_note = None
        if 0.45 <= acc <= 0.55:
            honesty_note = (
                "Model accuracy (~50%) indicates weak correlation between the provided "
                "features and warranty outcome in this dataset — predictions are close to chance level."
            )

        return {
            "error": None,
            "accuracy": acc, "precision": prec, "recall": rec, "f1": f1,
            "confusion_matrix": cm,
            "feature_importances": importances,
            "n_train": len(X_train), "n_test": len(X_test),
            "honesty_note": honesty_note,
        }
    except Exception as e:
        return {"error": f"Classification training failed: {e}"}


def train_regression_model(df: pd.DataFrame, n_estimators: int = 200, max_depth: int | None = None) -> dict:
    """
    Train a RandomForestRegressor to estimate Repair_Cost_USD from product
    category, usage age, and failure type. Returns metrics + feature importances.
    """
    try:
        feature_cols_cat = ["Brand", "Product_Category", "Failure_Mode"]
        feature_cols_num = ["Usage_Age_Months", "Customer_Rating"]

        work = df[feature_cols_cat + feature_cols_num + ["Repair_Cost_USD"]].dropna()
        if len(work) < 20:
            return {"error": "Not enough rows (need at least 20) to train a reliable model."}

        encoded, _ = _encode_categoricals(work, feature_cols_cat)
        X = encoded[feature_cols_cat + feature_cols_num]
        y = encoded["Repair_Cost_USD"]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        model = RandomForestRegressor(
            n_estimators=n_estimators, max_depth=max_depth, random_state=42, n_jobs=-1
        )
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        r2 = r2_score(y_test, preds)
        mae = mean_absolute_error(y_test, preds)
        rmse = float(np.sqrt(mean_squared_error(y_test, preds)))

        importances = dict(zip(X.columns, model.feature_importances_))
        importances = dict(sorted(importances.items(), key=lambda kv: kv[1], reverse=True))

        honesty_note = None
        if r2 < 0.15:
            honesty_note = (
                "R² is low, suggesting the available features explain little of the variance "
                "in repair cost for this dataset — treat cost predictions as directional only."
            )

        return {
            "error": None,
            "r2": r2, "mae": mae, "rmse": rmse,
            "feature_importances": importances,
            "n_train": len(X_train), "n_test": len(X_test),
            "honesty_note": honesty_note,
            "y_test": y_test.tolist(), "preds": preds.tolist(),
        }
    except Exception as e:
        return {"error": f"Regression training failed: {e}"}
