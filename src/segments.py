"""Customer-level K-Means segmentation using the generator's customer features."""

from __future__ import annotations

import pickle
from pathlib import Path

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

SEGMENT_FEATURES = ["orders_last_90d", "avg_order_value_inr", "customer_tenure_days"]


def build_customer_dataset(orders: pd.DataFrame) -> pd.DataFrame:
    """Return the 1,048 customer records and order-level refund evidence."""
    customers = orders.groupby("customer_id", as_index=False).agg(
        orders_last_90d=("orders_last_90d", "first"),
        avg_order_value_inr=("avg_order_value_inr", "first"),
        customer_tenure_days=("customer_tenure_days", "first"),
    )
    refunds = orders.groupby("customer_id", as_index=False).agg(
        positive_orders=("refund_requested", "sum"),
        order_count=("order_id", "nunique"),
    )
    return customers.merge(refunds, on="customer_id", validate="one_to_one")


def fit_segments(orders: pd.DataFrame, output_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Scale customer features, evaluate K=2..6, fit final K-Means and persist the mapping."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    customer = build_customer_dataset(orders)
    scaler = StandardScaler()
    x = scaler.fit_transform(customer[SEGMENT_FEATURES])
    rows = []
    candidates = {}
    for k in range(2, 7):
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = model.fit_predict(x)
        candidates[k] = (model, labels)
        rows.append({"k": k, "inertia": float(model.inertia_),
                     "silhouette": float(silhouette_score(x, labels))})
    scores = pd.DataFrame(rows)
    interior = scores.iloc[1:-1].copy()
    interior["inertia_curvature"] = (scores["inertia"].iloc[:-2].to_numpy()
                                      - 2 * scores["inertia"].iloc[1:-1].to_numpy()
                                      + scores["inertia"].iloc[2:].to_numpy())
    elbow_k = int(interior.loc[interior["inertia_curvature"].idxmax(), "k"])
    eligible = scores[scores["k"].between(elbow_k - 1, elbow_k + 1)]
    best_k = int(eligible.loc[eligible["silhouette"].idxmax(), "k"])
    model, labels = candidates[best_k]
    customer["segment"] = labels.astype(int)
    profile = customer.groupby("segment", as_index=False).agg(
        customer_count=("customer_id", "size"),
        orders_last_90d=("orders_last_90d", "mean"),
        avg_order_value_inr=("avg_order_value_inr", "mean"),
        customer_tenure_days=("customer_tenure_days", "mean"),
        positive_orders=("positive_orders", "sum"),
        order_count=("order_count", "sum"),
    )
    profile["order_level_refund_rate"] = profile["positive_orders"] / profile["order_count"]
    # Give stable, descriptive names based on the segment's dominant mean feature.
    ordered = profile.sort_values("avg_order_value_inr", ascending=False)["segment"].tolist()
    names = {}
    for rank, segment in enumerate(ordered):
        names[int(segment)] = ["High Basket Customers", "Active Customers", "Established Customers",
                               "Newer Customers", "Occasional Customers"][min(rank, 4)]
    profile["business_name"] = profile["segment"].map(names)
    customer["business_name"] = customer["segment"].map(names)
    mapping = customer[["customer_id", "segment"]].copy()
    artifact = {"scaler": scaler, "kmeans": model, "feature_columns": SEGMENT_FEATURES,
                "best_k": best_k, "business_names": names}
    models = output.parent.parent / "models"
    models.mkdir(parents=True, exist_ok=True)
    with (models / "segmenter.pkl").open("wb") as stream:
        pickle.dump(artifact, stream)
    mapping.to_csv(output / "customer_segments.csv", index=False)
    profile.to_csv(output / "customer_segment_profiles.csv", index=False)
    scores.attrs["best_k"] = best_k
    scores.attrs["elbow_k"] = elbow_k
    return customer, profile, scores


def attach_segments(orders: pd.DataFrame, customer_segments: pd.DataFrame) -> pd.DataFrame:
    """Join the required customer-to-segment mapping onto order rows."""
    return orders.merge(customer_segments[["customer_id", "segment"]],
                        on="customer_id", how="left", validate="many_to_one")
