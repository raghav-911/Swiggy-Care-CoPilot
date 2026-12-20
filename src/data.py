"""Order and ticket loading, audit, and cleaning helpers."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def read_orders(path: str | Path) -> pd.DataFrame:
    """Read order data, parsing the known date format when present."""
    return pd.read_csv(path)


def read_tickets(path: str | Path) -> pd.DataFrame:
    """Read ticket data from a CSV file."""
    return pd.read_csv(path)


def audit_orders(df: pd.DataFrame) -> dict[str, object]:
    """Return reproducible structural and numeric summaries for orders."""
    numeric = df.select_dtypes(include="number")
    return {
        "shape": df.shape,
        "dtypes": df.dtypes.astype(str).to_dict(),
        "missing": df.isna().sum().to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
        "numeric_describe": numeric.describe().to_dict(),
    }


def clean_orders(df: pd.DataFrame) -> pd.DataFrame:
    """Remove exact duplicates, parse dates, impute medians, and flag high values."""
    cleaned = df.drop_duplicates(keep="first").copy()
    cleaned["order_date"] = pd.to_datetime(cleaned["order_date"], format="%Y-%m-%d", errors="raise")
    for column in ("restaurant_rating", "customer_age"):
        if cleaned[column].isna().any():
            cleaned[column] = cleaned[column].fillna(cleaned[column].median())
    q1, q3 = cleaned["order_value_inr"].quantile([0.25, 0.75])
    upper = q3 + 1.5 * (q3 - q1)
    cleaned["is_high_value_order"] = (cleaned["order_value_inr"] > upper).astype("int8")
    return cleaned


def write_part_a_reports(df: pd.DataFrame, output_dir: str | Path) -> None:
    """Write audit and EDA markdown reports using values from the supplied data."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    report = audit_orders(df)
    audit_lines = [
        "# Data audit", "", f"- Shape: **{report['shape'][0]} rows × {report['shape'][1]} columns**",
        f"- Fully duplicated rows: **{report['duplicate_rows']}**", "", "## Column types", "",
        "| Column | Type | Missing |", "|---|---|---:|",
    ]
    for column, dtype in report["dtypes"].items():
        audit_lines.append(f"| `{column}` | `{dtype}` | {report['missing'][column]} |")
    audit_lines += ["", "## Numeric descriptive statistics", "", "```text",
                    pd.DataFrame(report["numeric_describe"]).to_string(), "```", "",
                    "## Cleaning decisions", "",
                    "Restaurant ratings are median-imputed because ratings are bounded and skew/outliers can pull a mean away from a typical rating. "
                    "Customer ages are median-imputed because the median is robust to unusually young or old synthetic values. "
                    "The selected medians are computed on the data at cleaning time; exact duplicates are removed first."]
    (output_dir / "data_audit.md").write_text("\n".join(audit_lines) + "\n", encoding="utf-8")

    columns = ["order_value_inr", "delivery_distance_km", "actual_delivery_min", "restaurant_rating"]
    summaries = df[columns].describe(percentiles=[0.25, 0.5, 0.75]).loc[["min", "25%", "50%", "75%", "max"]]
    skew = df[columns].skew().sort_values(key=lambda values: values.abs(), ascending=False)
    outlier_rows = []
    for column in columns:
        q1, q3 = df[column].quantile([0.25, 0.75])
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        count = int(((df[column] < lower) | (df[column] > upper)).sum())
        outlier_rows.append((column, lower, upper, count))
    correlations = df.select_dtypes(include="number").corr(numeric_only=True)["refund_requested"].drop("refund_requested")
    correlations = correlations.reindex(correlations.abs().sort_values(ascending=False).index)
    summary_table = ["| Statistic | " + " | ".join(columns) + " |", "|---|" + "---:|" * len(columns)]
    summary_table += ["| " + str(index) + " | " + " | ".join(f"{value:.3f}" for value in row) + " |"
                      for index, row in summaries.iterrows()]
    eda_lines = ["# Exploratory data analysis", "", "## Five-number summaries", "", *summary_table,
                 "", "## Skew and outliers", "", f"Largest absolute skew: **{skew.index[0]}** (skewness {skew.iloc[0]:.3f}). "
                 "A positive skew indicates a long upper tail; this is expected for order spend where occasional large baskets sit above many ordinary orders.",
                 "", "| Column | Lower fence | Upper fence | Outlier count |", "|---|---:|---:|---:|"]
    for column, lower, upper, count in outlier_rows:
        eda_lines.append(f"| {column} | {lower:.3f} | {upper:.3f} | {count} |")
    eda_lines += ["", "## Numeric correlations with refund_requested", "", "| Feature | Correlation |", "|---|---:|"]
    eda_lines += [f"| {name} | {value:.4f} |" for name, value in correlations.items()]
    eda_lines += ["", "## Feature preparation notes", "",
                  "`distance_band` uses right-closed bins: (−∞, 2] km = near; (2, 5] km = short; (5, 10] km = medium; (10, ∞) km = far. "
                  "Features are not scaled here because scaling is model-dependent: tree models do not need it, while later distance-based or linear models can fit scaling inside their training pipeline to avoid leakage."]
    for group in ("city_tier", "payment_mode", "weather"):
        rates = df.groupby(group, observed=True)["refund_requested"].mean().sort_values(ascending=False)
        eda_lines += ["", f"## Refund rates by {group}", "", "| Group | Refund rate |", "|---|---:|"]
        eda_lines += [f"| {name} | {value:.4%} |" for name, value in rates.items()]
    (output_dir / "eda_findings.md").write_text("\n".join(eda_lines) + "\n", encoding="utf-8")
