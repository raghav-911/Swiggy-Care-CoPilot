"""Generate deterministic synthetic orders, support tickets, and care policies."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
RANDOM_STATE = 42


def generate_data(output_dir: Path = RAW_DIR) -> None:
    """Write the project's synthetic source datasets using a fixed seed."""
    rng = np.random.default_rng(RANDOM_STATE)
    output_dir.mkdir(parents=True, exist_ok=True)
    n = 4_000

    city_tier = rng.choice(["Tier1", "Tier2", "Tier3"], n, p=[0.48, 0.37, 0.15])
    cities = {
        "Tier1": ["Bengaluru", "Mumbai", "Delhi", "Hyderabad"],
        "Tier2": ["Pune", "Jaipur", "Lucknow", "Kochi"],
        "Tier3": ["Mysuru", "Udaipur", "Nashik", "Mangaluru"],
    }
    city = [rng.choice(cities[tier]) for tier in city_tier]
    membership = rng.choice(["Basic", "Silver", "Gold"], n, p=[0.58, 0.27, 0.15])
    item_count = np.clip(rng.poisson(2.3, n) + 1, 1, 10)
    values = np.clip(rng.lognormal(mean=5.25, sigma=0.62, size=n), 90, 4_500).round(2)
    distance = np.clip(rng.gamma(shape=2.1, scale=2.2, size=n), 0.4, 28).round(2)
    promised = rng.integers(25, 56, n)
    weather = rng.choice(["Clear", "Rain", "Hot", "Storm"], n, p=[0.57, 0.23, 0.14, 0.06])
    delay = rng.normal(4.5, 13, n) + (weather == "Rain") * 9 + (weather == "Storm") * 18 + distance * 0.8
    actual = np.maximum(12, promised + delay.round()).astype(int)
    # Fixed authored fixtures required by the care-agent and compensation scenarios.
    promised[265:269] = 25
    actual[265:269] = [129, 54, 55, 85]  # ORD000266-269 delays: 104, 29, 30, and 60 minutes.
    ratings = np.clip(rng.normal(4.05, 0.72, n) - (actual > promised + 20) * 0.45, 1, 5).round(1)
    ages = np.clip(rng.normal(31, 9, n), 18, 70).round().astype(int)

    # A transparent synthetic label: late delivery and poor experience raise risk.
    logit = -2.5 + 0.055 * (actual - promised) + 0.00025 * (values - 450) + (ratings < 3.5) * 0.45
    probability = 1 / (1 + np.exp(-logit))
    refund = rng.binomial(1, probability)
    orders = pd.DataFrame({
        "order_id": [f"ORD{i:06d}" for i in range(1, n + 1)],
        "customer_id": [f"CUS{rng.integers(1, 1_501):06d}" for _ in range(n)],
        "order_date": rng.choice(pd.date_range("2025-01-01", "2025-12-31").strftime("%Y-%m-%d"), n),
        "city": city,
        "city_tier": city_tier,
        "cuisine_category": rng.choice(["Indian", "Chinese", "Italian", "Cafe", "Dessert", "Other"], n),
        "payment_mode": rng.choice(["UPI", "Card", "Cash", "Wallet"], n, p=[0.48, 0.25, 0.17, 0.10]),
        "weather": weather,
        "item_count": item_count,
        "membership_level": membership,
        "customer_age": ages,
        "order_value_inr": values,
        "delivery_distance_km": distance,
        "promised_delivery_min": promised,
        "actual_delivery_min": actual,
        "restaurant_rating": ratings,
        "refund_requested": refund,
    })
    orders.loc[rng.choice(n, 115, replace=False), "restaurant_rating"] = np.nan
    orders.loc[rng.choice(n, 90, replace=False), "customer_age"] = np.nan
    orders = pd.concat([orders, orders.iloc[[117]].copy()], ignore_index=True)
    orders.to_csv(output_dir / "orders.csv", index=False)

    categories = ["Late Delivery", "Refund", "Food Quality", "Missing Items", "Payment", "Other"]
    templates = {
        "Late Delivery": ["My order arrived late by {n} minutes.", "The delivery is delayed; when will it arrive?"],
        "Refund": ["Please refund my order.", "I want my money back for this order."],
        "Food Quality": ["The food was cold and poor quality.", "My meal was spilled on arrival."],
        "Missing Items": ["One item is missing from my order.", "The drink I ordered was not delivered."],
        "Payment": ["I was charged twice for this order.", "My payment failed but money was deducted."],
        "Other": ["I need help with my account.", "Please update my delivery instructions."],
    }
    tickets = []
    for i in range(1, 1_201):
        category = rng.choice(categories)
        order = orders.iloc[int(rng.integers(0, n))]
        # Add realistic low-context wording shared across categories so the
        # classifier evaluation contains genuine, irreducibly ambiguous cases.
        if rng.random() < 0.08:
            template = rng.choice(["I need help with my order.", "Please check my order."])
        else:
            template = rng.choice(templates[category])
        tickets.append({
            "ticket_id": f"TKT{i:06d}", "order_id": order.order_id,
            "customer_id": order.customer_id,
            "ticket_text": template.format(n=int(rng.integers(5, 120))), "category": category,
        })
    pd.DataFrame(tickets).to_csv(output_dir / "tickets.csv", index=False)

    (output_dir / "policies.md").write_text(
        "# Swiggy Care Policies (synthetic)\n\n"
        "### P01 — Delay compensation: under 30 minutes\n"
        "For a verified delivery delay below 30 minutes, compensation is INR 0.\n\n"
        "### P01 — Delay compensation: 30 to 59 minutes\n"
        "For verified delays of 30 to 59 minutes inclusive, compensation is INR 50.\n\n"
        "### P01 — Delay compensation: 60 minutes or more\n"
        "For verified delays of 60 minutes or more, compensation is INR 100.\n\n"
        "### P02 — Missing items: report window\n"
        "Report missing items within 24 hours of delivery.\n\n"
        "### P02 — Missing items: remedy\n"
        "Support verifies the order and may refund the value of a confirmed missing item.\n\n"
        "### P03 — Food quality: report window\n"
        "Report food quality concerns within 24 hours and include a description of the issue.\n\n"
        "### P03 — Food quality: review\n"
        "Support reviews food quality cases before deciding on an appropriate remedy.\n\n"
        "### P04 — Refunds: payment method\n"
        "Approved refunds return to the original payment method.\n\n"
        "### P04 — Refunds: processing time\n"
        "An approved refund may take 5 to 7 business days to process.\n\n"
        "### P05 — Duplicate charge: verification\n"
        "Support verifies a reported duplicate charge before reversing it.\n\n"
        "### P05 — Duplicate charge: unresolved payment\n"
        "A confirmed duplicate charge is reversed. Contact support if it remains after 7 business days.\n\n"
        "### P05 — Failed payment: deduction\n"
        "If a failed payment was deducted, contact support with the transaction details; allow up to 7 business days for reversal.\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    generate_data()
