"""Feature construction for the generated order table."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create date, delay, basket, distance and encoded category features."""
    features = df.copy()
    if not pd.api.types.is_datetime64_any_dtype(features["order_date"]):
        features["order_date"] = pd.to_datetime(features["order_date"], format="%Y-%m-%d", errors="raise")
    features["order_month"] = features["order_date"].dt.month.astype("int8")
    features["order_dayofweek"] = features["order_date"].dt.day_of_week.astype("int8")
    features["is_weekend"] = features["order_dayofweek"].ge(5).astype(bool)
    features["delay_min"] = features["actual_delivery_min"] - features["promised_eta_min"]
    features["delay_ratio"] = features["delay_min"] / features["promised_eta_min"].replace(0, pd.NA)
    features["value_per_item"] = features["order_value_inr"] / features["items_count"].clip(lower=1)
    features["distance_band"] = pd.cut(
        features["delivery_distance_km"], [-float("inf"), 2, 5, 10, float("inf")],
        labels=["near", "short", "medium", "far"], include_lowest=True,
    ).astype("string")
    features["membership_level_code"] = features["membership_level"].map(
        {"Basic": 0, "Silver": 1, "Gold": 2}).astype("int8")
    return pd.get_dummies(features, columns=["city_tier", "cuisine_category", "payment_mode", "weather"],
                          prefix_sep="_", dtype="int8")


if __name__ == "__main__":
    from src.data import clean_orders, read_orders

    raw = read_orders(ROOT / "data" / "raw" / "orders.csv")
    clean = clean_orders(raw)
    result = build_features(clean)
    path = ROOT / "data" / "processed" / "orders_features.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(path, index=False, date_format="%Y-%m-%d")
    print(f"features={result.shape}; distance_missing={int(result['distance_band'].isna().sum())}")
