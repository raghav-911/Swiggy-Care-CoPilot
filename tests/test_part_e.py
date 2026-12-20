"""Focused checks for Part E tools, routing, and session memory."""

import unittest

from src.agent import CareSession, run_agent
from src.memory import MAX_CONTEXT_TOKENS, Memory
from src.tools import check_delay_compensation, get_order_details


class PartETests(unittest.TestCase):
    def test_order_and_compensation_boundaries(self):
        expected = {"ORD000267": (29, 0), "ORD000268": (30, 50),
                    "ORD000269": (60, 100), "ORD000266": (104, 100)}
        for order_id, (delay, compensation) in expected.items():
            self.assertEqual(get_order_details(order_id)["delay_min"], delay)
            self.assertEqual(check_delay_compensation(order_id)["compensation_inr"], compensation)

    def test_invalid_and_unknown_ids(self):
        malformed = run_agent("Check ORD123 for me.", CareSession())
        unknown = run_agent("Check ORD999999 for me.", CareSession())
        self.assertEqual(malformed["tools_called"], [])
        self.assertEqual(unknown["tools_called"], ["get_order_details"])

    def test_late_order_route_and_trace_contract(self):
        result = run_agent("Check compensation for ORD000266; it was late.", CareSession())
        self.assertEqual(result["tools_called"], ["get_order_details", "check_delay_compensation", "search_policy"])
        self.assertTrue(all({"thought", "action", "action_input", "observation"} <= entry.keys()
                            for entry in result["trace"]))

    def test_memory_keeps_durable_facts_and_bounds_prompt_history(self):
        memory = Memory()
        memory.add_user("Hi, my name is Aarav and I am from Pune.")
        memory.add_user("My order ORD000266 arrived late.")
        for _ in range(12):
            memory.add_ai("A short assistant response.")
        memory.add_user("What city and order did I mention?")
        facts = memory.facts_view()
        self.assertEqual(facts["customer_name"], "Aarav")
        self.assertEqual(facts["city"], "Pune")
        self.assertEqual(facts["last_order_id"], "ORD000266")
        self.assertLessEqual(memory.history_token_count(), MAX_CONTEXT_TOKENS)
        self.assertEqual(len(memory.vector_memory), 3)
        self.assertGreaterEqual(len(memory.recall("late order", k=2)), 1)

    def test_remembered_order_question_does_not_rerun_order_tools(self):
        session = CareSession()
        run_agent("Hi, my name is Aarav and I am from Pune.", session)
        run_agent("My order ORD000266 arrived late. Please check compensation.", session)
        result = run_agent("What was my late order ID, and what is my name?", session)
        self.assertEqual(result["tools_called"], [])
        self.assertIn("ORD000266", result["answer"])
        self.assertIn("Aarav", result["answer"])


if __name__ == "__main__":
    unittest.main()
