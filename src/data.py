"""Order and ticket loading, audit, cleaning, and Part A reports."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def read_orders(path: str | Path) -> pd.DataFrame:
    """Read generated order rows without changing their raw representation."""
    return pd.read_csv(path)


def read_tickets(path: str | Path) -> pd.DataFrame:
    """Read generated support tickets."""
    return pd.read_csv(path)


def audit_orders(df: pd.DataFrame) -> dict[str, object]:
    """Return shape, types, null counts, duplicate count, and numeric describe."""
    return {
        "shape": df.shape,
        "dtypes": df.dtypes.astype(str).to_dict(),
        "missing": df.isna().sum().to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
        "numeric_describe": df.select_dtypes(include="number").describe(),
    }


def clean_orders(df: pd.DataFrame) -> pd.DataFrame:
    """Remove exact duplicates, parse DD-MM-YYYY dates, impute medians and flag spend outliers."""
    cleaned = df.drop_duplicates(keep="first").copy()
    cleaned["order_date"] = pd.to_datetime(cleaned["order_date"], format="%d-%m-%Y", errors="raise")
    for column in ("restaurant_rating", "customer_age"):
        cleaned[column] = cleaned[column].fillna(cleaned[column].median())
    q1, q3 = cleaned["order_value_inr"].quantile([0.25, 0.75])
    upper_fence = q3 + 1.5 * (q3 - q1)
    cleaned["is_high_value_order"] = cleaned["order_value_inr"].gt(upper_fence).astype(bool)
    return cleaned


def write_part_a_reports(df: pd.DataFrame, output_dir: str | Path) -> None:
    """Write the raw audit and EDA findings directly from the generated orders."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    audit = audit_orders(df)
    audit_lines = [
        "# Data audit", "", f"- Raw shape: **{audit['shape'][0]} rows × {audit['shape'][1]} columns**",
        f"- Fully duplicated rows: **{audit['duplicate_rows']}**", "", "## Per-column dtype and missing values", "",
        "| Column | dtype | Missing |", "|---|---|---:|",
    ]
    for column, dtype in audit["dtypes"].items():
        audit_lines.append(f"| `{column}` | `{dtype}` | {audit['missing'][column]} |")
    audit_lines += ["", "## Numeric describe", "", audit["numeric_describe"].to_markdown(floatfmt=".3f"),
                    "", "## Cleaning choices", "",
                    "Exact duplicate rows are removed before imputation, leaving one row per order. Restaurant ratings are filled with the cleaned-data median because the median is robust to skew and extreme values; customer ages use the median because age is bounded and a typical age is more informative than an outlier-sensitive mean. The IQR high-value flag preserves unusual baskets for analysis instead of deleting potentially valid orders.",
                    "", "## Feature engineering choices", "",
                    "The distance bands use right-closed edges: (-∞, 2] km = near; (2, 5] km = short; (5, 10] km = medium; (10, ∞) km = far. Membership is explicitly encoded Basic=0, Silver=1, Gold=2; alphabetical integer codes would impose a different, incorrect order. Scaling is deferred to the modelling pipeline so scaling parameters can be fitted on the training split rather than leaking test-set information. Cleaning and customer segment features use all source rows by design, which is a known simplification."]
    (output / "data_audit.md").write_text("\n".join(audit_lines) + "\n", encoding="utf-8")

    columns = ["order_value_inr", "delivery_distance_km", "actual_delivery_min", "restaurant_rating"]
    summary = df[columns].describe(percentiles=[0.25, 0.5, 0.75]).loc[["min", "25%", "50%", "75%", "max"]]
    skew = df[columns].skew().sort_values(key=lambda values: values.abs(), ascending=False)
    outliers = []
    for column in columns:
        q1, q3 = df[column].quantile([0.25, 0.75])
        iqr = q3 - q1
        low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        count = int(((df[column] < low) | (df[column] > high)).sum())
        outliers.append({"column": column, "lower_fence": low, "upper_fence": high, "outliers": count})
    numeric = df.select_dtypes(include="number")
    correlations = numeric.corr()["refund_requested"].drop("refund_requested")
    correlations = correlations.reindex(correlations.abs().sort_values(ascending=False).index)
    lines = ["# Exploratory data analysis", "", "## Five-number summaries", "",
             "| Statistic | order_value_inr | delivery_distance_km | actual_delivery_min | restaurant_rating |",
             "|---|---:|---:|---:|---:|"]
    for statistic, row in summary.iterrows():
        lines.append(f"| {statistic} | " + " | ".join(f"{row[column]:.3f}" for column in columns) + " |")
    lines += ["", "## Skew and IQR outliers", "",
              f"The largest absolute skew is `{skew.index[0]}` ({skew.iloc[0]:.4f}); its long tail reflects a small number of unusually large values relative to typical observations.",
              "", "| Column | Lower fence | Upper fence | Outlier count |", "|---|---:|---:|---:|"]
    lines += [f"| {row['column']} | {row['lower_fence']:.3f} | {row['upper_fence']:.3f} | {row['outliers']} |" for row in outliers]
    lines += ["", "## Correlation with refund_requested, sorted by absolute value", "", "| Numeric column | Correlation |", "|---|---:|"]
    lines += [f"| {name} | {value:.5f} |" for name, value in correlations.items()]
    for group in ("city_tier", "payment_mode", "weather"):
        rates = df.groupby(group, dropna=False)["refund_requested"].agg(["mean", "count"]).sort_values("mean", ascending=False)
        lines += ["", f"## Refund rate by {group}", "", "| Group | Orders | Refund rate |", "|---|---:|---:|"]
        lines += [f"| {name} | {int(row['count'])} | {row['mean']:.2%} |" for name, row in rates.iterrows()]
    (output / "eda_findings.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raw = read_orders(ROOT / "data" / "raw" / "orders.csv")
    write_part_a_reports(raw, ROOT / "docs")
    clean = clean_orders(raw)
    clean.to_csv(ROOT / "data" / "processed" / "orders_clean.csv", index=False, date_format="%Y-%m-%d")
    print(f"raw={raw.shape}; duplicates={raw.duplicated().sum()}; cleaned={clean.shape}; missing={int(clean.isna().sum().sum())}")
