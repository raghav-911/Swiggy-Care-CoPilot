"""Customer-level aggregation and K-Means segmentation."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


SEGMENT_FEATURES = ["orders_last_90d", "avg_order_value_inr", "customer_tenure_days"]


def build_customer_dataset(orders: pd.DataFrame) -> pd.DataFrame:
    """Aggregate customers with orders in the 90 days ending at the data snapshot."""
    data = orders.copy()
    data["order_date"] = pd.to_datetime(data["order_date"], format="%Y-%m-%d", errors="raise")
    snapshot = data["order_date"].max()
    recent = data[data["order_date"] >= snapshot - pd.Timedelta(days=89)]
    first_order = data.groupby("customer_id")["order_date"].min()
    lifetime = data.groupby("customer_id").agg(
        lifetime_order_count=("order_id", "nunique"),
        lifetime_avg_order_value=("order_value_inr", "mean"),
        lifetime_refund_rate=("refund_requested", "mean"),
        lifetime_positive_orders=("refund_requested", "sum"),
    )
    customer = recent.groupby("customer_id").agg(
        orders_last_90d=("order_id", "nunique"),
        orders_for_refund_rate=("order_id", "nunique"),
        avg_order_value_inr=("order_value_inr", "mean"),
        refund_rate=("refund_requested", "mean"),
        positive_orders=("refund_requested", "sum"),
    ).reindex(lifetime.index)
    customer["orders_last_90d"] = customer["orders_last_90d"].fillna(0).astype(int)
    customer["orders_for_refund_rate"] = customer["orders_for_refund_rate"].fillna(lifetime["lifetime_order_count"])
    customer["avg_order_value_inr"] = customer["avg_order_value_inr"].fillna(lifetime["lifetime_avg_order_value"])
    customer["refund_rate"] = customer["refund_rate"].fillna(lifetime["lifetime_refund_rate"])
    customer["positive_orders"] = customer["positive_orders"].fillna(lifetime["lifetime_positive_orders"])
    customer["customer_tenure_days"] = (snapshot - first_order.reindex(customer.index)).dt.days.clip(lower=0)
    customer = customer.reset_index()
    return customer[["customer_id", *SEGMENT_FEATURES, "refund_rate", "positive_orders", "orders_for_refund_rate"]]


def fit_segments(orders: pd.DataFrame, output_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Select K using silhouette and inertia, fit it, and write customer profiles."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    customer = build_customer_dataset(orders)
    scaler = StandardScaler()
    x = scaler.fit_transform(customer[SEGMENT_FEATURES])
    candidates = []
    models = {}
    for k in range(2, 7):
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = model.fit_predict(x)
        candidates.append({"k": k, "inertia": float(model.inertia_),
                           "silhouette": float(silhouette_score(x, labels))})
        models[k] = (model, labels)
    scores = pd.DataFrame(candidates)
    # Use the inertia curvature to find the elbow, then silhouette to choose within
    # the elbow neighborhood so both cluster compactness and separation inform K.
    interior = scores.iloc[1:-1].copy()
    interior["inertia_curvature"] = (
        scores["inertia"].iloc[:-2].to_numpy()
        - 2 * scores["inertia"].iloc[1:-1].to_numpy()
        + scores["inertia"].iloc[2:].to_numpy()
    )
    elbow_k = int(interior.loc[interior["inertia_curvature"].idxmax(), "k"])
    eligible = scores[scores["k"].between(elbow_k - 1, elbow_k + 1)]
    best_k = int(eligible.loc[eligible["silhouette"].idxmax(), "k"])
    model, labels = models[best_k]
    customer["segment_id"] = labels.astype(int)
    profile = customer.groupby("segment_id").agg(
        customer_count=("customer_id", "size"),
        orders_last_90d=("orders_last_90d", "mean"),
        avg_order_value_inr=("avg_order_value_inr", "mean"),
        customer_tenure_days=("customer_tenure_days", "mean"),
        positive_orders=("positive_orders", "sum"),
        orders_for_refund_rate=("orders_for_refund_rate", "sum"),
    ).reset_index()
    profile["order_level_refund_rate"] = profile["positive_orders"] / profile["orders_for_refund_rate"]
    by_id = profile.set_index("segment_id")
    name_map: dict[int, str] = {}
    remaining = set(int(segment) for segment in profile["segment_id"])
    if remaining:
        high_value = int(by_id["avg_order_value_inr"].idxmax())
        name_map[high_value] = "High Basket Customers"
        remaining.remove(high_value)
    if remaining:
        active = int(by_id.loc[list(remaining), "orders_last_90d"].idxmax())
        name_map[active] = "Most Active Customers"
        remaining.remove(active)
    if remaining:
        newer = int(by_id.loc[list(remaining), "customer_tenure_days"].idxmin())
        name_map[newer] = "Newer Customers"
        remaining.remove(newer)
    for segment in remaining:
        name_map[segment] = "Established Customers"
    customer["segment_name"] = customer["segment_id"].map(name_map)
    customer["segment_customer_count"] = customer.groupby("segment_id")["customer_id"].transform("size")
    for feature in SEGMENT_FEATURES:
        customer[f"segment_mean_{feature}"] = customer["segment_id"].map(
            profile.set_index("segment_id")[feature])
    customer["segment_order_refund_rate"] = customer["segment_id"].map(
        profile.set_index("segment_id")["order_level_refund_rate"])
    profile["business_name"] = profile["segment_id"].map(name_map)

    segmenter = {"scaler": scaler, "kmeans": model, "feature_columns": SEGMENT_FEATURES, "best_k": best_k}
    model_dir = output_dir.parent.parent / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    with (model_dir / "segmenter.pkl").open("wb") as stream:
        pickle.dump(segmenter, stream)
    customer.to_csv(output_dir / "customer_segments.csv", index=False)
    profile.to_csv(output_dir / "customer_segment_profiles.csv", index=False)
    # Segment results are joined onto order-level rows later in train.py.
    scores.attrs["elbow_k"] = elbow_k
    return customer, profile, scores


def attach_segments(orders: pd.DataFrame, customer_segments: pd.DataFrame) -> pd.DataFrame:
    """Join customer segment labels and profile fields to each order."""
    return orders.merge(
        customer_segments[["customer_id", "segment_id", "segment_name", "segment_order_refund_rate"]],
        on="customer_id", how="left", validate="many_to_one",
    )
