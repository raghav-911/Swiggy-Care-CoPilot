"""Load the versioned refund model and predict one or many cleaned orders."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.features import build_features

ROOT = Path(__file__).resolve().parents[1]
RISK_THRESHOLD = 0.2


def feature_matrix(orders: pd.DataFrame) -> pd.DataFrame:
    """Select model predictors and one-hot encode the customer segment."""
    excluded = {"order_id", "customer_id", "order_date", "city", "membership_level", "refund_requested",
                "business_name", "positive_orders", "order_count"}
    x = orders[[column for column in orders.columns if column not in excluded]].copy()
    if "distance_band" in x:
        x["distance_band"] = x["distance_band"].astype("string")
    if "segment" in x:
        x["segment"] = x["segment"].astype("string")
    categorical = [column for column in ("distance_band", "segment") if column in x]
    if categorical:
        x = pd.get_dummies(x, columns=categorical, prefix=categorical, dtype="int8")
    return x.replace([np.inf, -np.inf], np.nan).fillna(0).astype(float)


def load_model(version: str = "v2") -> dict[str, Any]:
    """Load a saved `v1` baseline or `v2` champion bundle with joblib."""
    if version not in {"v1", "v2"}:
        raise ValueError("version must be 'v1' or 'v2'")
    path = ROOT / "models" / f"model_{version}.pkl"
    if not path.is_file():
        raise FileNotFoundError(f"Model artifact not found: {path}")
    return joblib.load(path)


def _prepare_orders(orders: pd.DataFrame, bundle: dict[str, Any]) -> pd.DataFrame:
    """Build Part A features, attach segments, and align to the trained schema."""
    features = build_features(orders)
    path = ROOT / "data" / "processed" / "customer_segments.csv"
    if not path.exists():
        raise FileNotFoundError("customer_segments.csv is missing; run src.train first")
    segments = pd.read_csv(path, usecols=["customer_id", "segment"])
    features = features.merge(segments.drop_duplicates("customer_id"), on="customer_id", how="left")
    x = feature_matrix(features)
    return x.reindex(columns=bundle["feature_columns"], fill_value=0)


def predict_one(order_dict: dict[str, Any], version: str = "v2") -> float:
    """Return the probability of a refund request for one cleaned order."""
    required = {"order_id", "customer_id", "order_date", "order_hour", "city", "city_tier",
                "cuisine_category", "membership_level", "payment_mode", "weather", "items_count",
                "order_value_inr", "delivery_distance_km", "promised_eta_min", "actual_delivery_min",
                "restaurant_rating", "customer_age", "customer_tenure_days", "orders_last_90d",
                "avg_order_value_inr", "is_high_value_order"}
    missing = required - set(order_dict)
    if missing:
        raise ValueError(f"Missing cleaned-order fields: {', '.join(sorted(missing))}")
    bundle = load_model(version)
    x = _prepare_orders(pd.DataFrame([order_dict]), bundle)
    return float(bundle["estimator"].predict_proba(x)[:, 1][0])


def predict_batch(input_csv: str | Path, output_csv: str | Path, version: str = "v2") -> pd.DataFrame:
    """Verify 20 individual probabilities, then write probabilities and flags."""
    orders = pd.read_csv(input_csv)
    bundle = load_model(version)
    x = _prepare_orders(orders, bundle)
    probabilities = bundle["estimator"].predict_proba(x)[:, 1]
    if len(orders):
        count = min(20, len(orders))
        individual = np.asarray([predict_one(orders.iloc[index].to_dict(), version=version) for index in range(count)])
        if not np.allclose(probabilities[:count], individual, rtol=0.0, atol=1e-9):
            raise RuntimeError("Batch and individual predictions differ by more than 1e-9")
    result = orders[[column for column in ("order_id", "customer_id") if column in orders]].copy()
    result["risk_probability"] = probabilities
    result["risk_flag"] = probabilities >= RISK_THRESHOLD
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_csv, index=False)
    return result
