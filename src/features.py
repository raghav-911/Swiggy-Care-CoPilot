"""Feature derivation for clean synthetic orders."""

from __future__ import annotations

import pandas as pd


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create temporal, delivery, value, membership, and one-hot features."""
    features = df.copy()
    if not pd.api.types.is_datetime64_any_dtype(features["order_date"]):
        features["order_date"] = pd.to_datetime(features["order_date"], format="%Y-%m-%d", errors="raise")
    features["order_month"] = features["order_date"].dt.month.astype("int8")
    features["order_dayofweek"] = features["order_date"].dt.day_of_week.astype("int8")
    features["is_weekend"] = features["order_dayofweek"].ge(5).astype("int8")
    features["delay_min"] = (features["actual_delivery_min"] - features["promised_delivery_min"]).clip(lower=0)
    features["delay_ratio"] = features["delay_min"] / features["promised_delivery_min"].clip(lower=1)
    features["value_per_item"] = features["order_value_inr"] / features["item_count"].clip(lower=1)
    features["distance_band"] = pd.cut(
        features["delivery_distance_km"], bins=[-float("inf"), 2, 5, 10, float("inf")],
        labels=["near", "short", "medium", "far"], right=True,
    ).astype("string")
    membership_codes = {"Basic": 0, "Silver": 1, "Gold": 2}
    features["membership_level_code"] = features["membership_level"].map(membership_codes).astype("int8")
    features = pd.get_dummies(
        features, columns=["city_tier", "cuisine_category", "payment_mode", "weather"],
        prefix_sep="_", dtype="int8",
    )
    return features
