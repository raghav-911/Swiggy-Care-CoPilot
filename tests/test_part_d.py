"""Focused checks for Part D chunking and deterministic answers."""

import unittest
from pathlib import Path

from src.llm import mock_llm
from src.rag import (IN_SCOPE_QUESTIONS, OUT_OF_SCOPE_QUESTIONS, answer,
                     build_prompt, chunk_by_section, chunk_fixed_size)


class PartDTests(unittest.TestCase):
    def test_chunk_contract(self):
        text = Path("data/raw/policies.md").read_text(encoding="utf-8")
        sections = chunk_by_section(text)
        fixed = chunk_fixed_size(text, 200)
        self.assertEqual(len(sections), 12)
        self.assertTrue(all(chunk["policy_id"].startswith("P") for chunk in sections))
        self.assertEqual(len(fixed), 8)
        self.assertTrue(all(chunk["policy_ids"] for chunk in fixed))

    def test_mock_llm_cites_first_runtime_chunk_and_refuses_empty(self):
        prompt = build_prompt("What about a failed payment?", [
            {"policy_id": "P05", "text": "Contact support about a failed payment."},
            {"policy_id": "P01", "text": "Delay compensation."},
        ], history="Customer name: Aarav")
        answer = mock_llm(prompt)
        self.assertIn("Aarav", answer)
        self.assertIn("[P05]", answer)
        self.assertNotIn("[P01]", answer)
        self.assertEqual(mock_llm(build_prompt("Who owns Swiggy?", [])),
                         "No policy found for this question.")

    def test_authored_questions_cite_or_refuse_as_expected(self):
        required_answers = {"Q01": "INR 0", "Q02": "INR 50", "Q03": "INR 50",
                            "Q04": "INR 100", "Q05": "INR 100"}
        for _, query, expected_policy in IN_SCOPE_QUESTIONS:
            result = answer(query)
            self.assertIn(f"[{expected_policy}]", result, query)
            self.assertNotEqual(result, "No policy found for this question.")
            question_id = next(qid for qid, candidate, _ in IN_SCOPE_QUESTIONS if candidate == query)
            if question_id in required_answers:
                self.assertIn(required_answers[question_id], result)
        for query in OUT_OF_SCOPE_QUESTIONS:
            self.assertEqual(answer(query), "No policy found for this question.")


if __name__ == "__main__":
    unittest.main()
