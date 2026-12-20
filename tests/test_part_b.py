"""Focused checks for Part B segment and risk prediction artifacts."""

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.predict import RISK_THRESHOLD, load_model, predict_batch, predict_one
from src.segments import build_customer_dataset


class PartBTests(unittest.TestCase):
    def test_customer_dataset_has_one_row_per_customer(self):
        orders = pd.read_csv("data/processed/orders_clean.csv")
        customers = build_customer_dataset(orders)
        self.assertEqual(len(customers), orders["customer_id"].nunique())
        self.assertFalse(customers["customer_id"].duplicated().any())

    def test_saved_models_and_one_batch_agreement(self):
        clean = pd.read_csv("data/processed/orders_clean.csv")
        for version in ("v1", "v2"):
            self.assertEqual(load_model(version)["version"], version)
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "predictions.csv"
            batch = predict_batch("data/processed/orders_clean.csv", output).head(20)
            individual = [predict_one(clean.iloc[index].to_dict()) for index in range(20)]
            saved = pd.read_csv(output)
            self.assertIn("risk_flag", saved.columns)
        self.assertLessEqual(max(abs(batch["risk_probability"].to_numpy() - individual)), 1e-9)
        self.assertTrue((batch["risk_flag"].to_numpy() == (batch["risk_probability"].to_numpy() >= RISK_THRESHOLD)).all())


if __name__ == "__main__":
    unittest.main()
