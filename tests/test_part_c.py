"""Focused checks for Part C text cleaning, model, and routing output."""

import unittest

import numpy as np
import torch

from src.text import CLASS_NAMES, TicketMLP, classify_ticket, clean_text, preprocess, tfidf_manual


class PartCTests(unittest.TestCase):
    def test_cleaning_order_removes_identifiers_and_markup(self):
        text = "HELP @Aarav #Urgent https://example.com ORD123456: order 42!"
        self.assertEqual(clean_text(text), ["help", "order"])
        self.assertEqual(preprocess(text), "help order")

    def test_manual_tfidf_formula(self):
        result = tfidf_manual(["apple apple pear", "pear plum"], 0, "apple")
        self.assertAlmostEqual(result["tf"], 2 / 3)
        self.assertAlmostEqual(result["idf"], np.log(2 / 1))
        self.assertAlmostEqual(result["tfidf"], 2 / 3 * np.log(2))

    def test_embedding_model_and_ticket_classifier_artifacts(self):
        model = TicketMLP()
        logits = model(torch.zeros((3, 384)))
        self.assertEqual(tuple(logits.shape), (3, 6))
        category, confidence = classify_ticket("My order arrived late")
        self.assertIn(category, CLASS_NAMES)
        self.assertGreaterEqual(confidence, 0.0)
        self.assertLessEqual(confidence, 1.0)


if __name__ == "__main__":
    unittest.main()
