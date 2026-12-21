"""Focused checks for Part A data preparation."""

import unittest

from src.data import clean_orders, read_orders
from src.features import build_features


class PartATests(unittest.TestCase):
    def test_cleaning_acceptance(self):
        raw = read_orders("data/raw/orders.csv")
        clean = clean_orders(raw)
        self.assertEqual(len(clean), 4000)
        self.assertFalse(clean.isna().any().any())
        self.assertFalse(clean["order_id"].duplicated().any())
        self.assertEqual(str(clean["is_high_value_order"].dtype), "bool")

    def test_feature_contract(self):
        clean = clean_orders(read_orders("data/raw/orders.csv"))
        features = build_features(clean)
        required = {
            "order_month", "order_dayofweek", "is_weekend", "delay_min", "delay_ratio",
            "value_per_item", "distance_band", "membership_level_code", "customer_id",
            "order_id", "refund_requested", "city_tier_Metro", "weather_Rain",
        }
        self.assertTrue(required.issubset(features.columns))
        codes = clean.assign(code=clean["membership_level"].map({"Basic": 0, "Silver": 1, "Gold": 2}))
        self.assertEqual(codes.groupby("membership_level")["code"].first().to_dict(),
                         {"Basic": 0, "Gold": 2, "Silver": 1})
        self.assertEqual(len(features), 4000)


if __name__ == "__main__":
    unittest.main()
