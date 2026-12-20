"""Refund-risk model loading, one-order prediction, and batch prediction."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.features import build_features

ROOT = Path(__file__).resolve().parents[1]
RISK_THRESHOLD = 0.2  # Replaced with the Part B cost-selected threshold by src.train.


def feature_matrix(orders: pd.DataFrame) -> pd.DataFrame:
    """Build numeric model inputs with segment and distance-band one-hot columns."""
    excluded = {"order_id", "customer_id", "order_date", "city", "membership_level", "refund_requested",
                "segment_name", "segment_order_refund_rate", "segment_customer_count",
                "segment_mean_orders_last_90d", "segment_mean_avg_order_value_inr",
                "segment_mean_customer_tenure_days"}
    x = orders[[column for column in orders.columns if column not in excluded]].copy()
    for category in ("distance_band", "segment_id"):
        if category in x.columns:
            if category == "segment_id":
                x[category] = pd.to_numeric(x[category], errors="coerce").astype("Int64").astype("string")
            else:
                x[category] = x[category].astype("string")
    dummy_categories = [name for name in ("distance_band", "segment_id") if name in x]
    if dummy_categories:
        prefix = ["distance_band" if name == "distance_band" else "segment" for name in dummy_categories]
        x = pd.get_dummies(x, columns=dummy_categories, prefix=prefix, dtype="int8")
    x = x.replace([np.inf, -np.inf], np.nan).fillna(0)
    return x.astype(float)


def load_model(version: str = "v2") -> dict[str, Any]:
    """Load a saved model bundle such as `v1` or `v2`."""
    if version not in {"v1", "v2"}:
        raise ValueError("version must be 'v1' or 'v2'")
    path = ROOT / "models" / f"model_{version}.pkl"
    if not path.is_file():
        raise FileNotFoundError(f"Model artifact not found: {path}")
    with path.open("rb") as stream:
        return pickle.load(stream)


def _attach_customer_segment(orders: pd.DataFrame) -> pd.DataFrame:
    """Look up an existing customer's segment, leaving unseen customers unassigned."""
    path = ROOT / "data" / "processed" / "customer_segments.csv"
    if not path.is_file():
        raise FileNotFoundError("customer_segments.csv is missing; run src.train first")
    segments = pd.read_csv(path, usecols=["customer_id", "segment_id"])
    return orders.merge(segments.drop_duplicates("customer_id"), on="customer_id", how="left", validate="many_to_one")


def _prepare_orders(orders: pd.DataFrame, model_bundle: dict[str, Any]) -> pd.DataFrame:
    """Build engineered model features and align them to the saved model schema."""
    engineered = build_features(orders)
    engineered = _attach_customer_segment(engineered)
    x = feature_matrix(engineered)
    return x.reindex(columns=model_bundle["feature_columns"], fill_value=0)


def predict_one(order_dict: dict[str, Any], version: str = "v2") -> float:
    """Return refund probability for one cleaned order using the requested model."""
    required = {"customer_id", "order_date", "order_value_inr", "delivery_distance_km",
                "promised_delivery_min", "actual_delivery_min", "restaurant_rating", "customer_age",
                "item_count", "membership_level", "city_tier", "cuisine_category", "payment_mode", "weather"}
    missing = required - set(order_dict)
    if missing:
        raise ValueError(f"Missing cleaned-order fields: {', '.join(sorted(missing))}")
    bundle = load_model(version)
    x = _prepare_orders(pd.DataFrame([order_dict]), bundle)
    return float(bundle["estimator"].predict_proba(x)[:, 1][0])


def predict_batch(input_csv: str | Path, output_csv: str | Path, version: str = "v2") -> pd.DataFrame:
    """Verify 20 rows against single prediction, then save batch risk probabilities."""
    input_path, output_path = Path(input_csv), Path(output_csv)
    orders = pd.read_csv(input_path)
    bundle = load_model(version)
    x = _prepare_orders(orders, bundle)
    result = orders[[column for column in ("order_id", "customer_id") if column in orders]].copy()
    probabilities = bundle["estimator"].predict_proba(x)[:, 1]
    if len(orders):
        check_count = min(20, len(orders))
        individual = np.asarray([predict_one(orders.iloc[index].to_dict(), version=version)
                                 for index in range(check_count)])
        if not np.allclose(probabilities[:check_count], individual, rtol=0.0, atol=1e-9):
            raise RuntimeError("Batch and individual probabilities differ by more than 1e-9")
    result["risk_probability"] = probabilities
    result["risk_flag"] = probabilities >= RISK_THRESHOLD
    result.to_csv(output_path, index=False)
    return result
