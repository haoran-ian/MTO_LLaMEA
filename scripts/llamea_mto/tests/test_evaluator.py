"""Contract checks for the real MTO evaluator, without remote LLM calls."""

import unittest

import numpy as np
from llamea import Solution

from scripts.llamea_mto.evaluator import BudgetExceeded, MTOEvaluator, Settings, score_code
from scripts.llamea_mto.llm import OfflineLLM


class MTOIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.evaluator = MTOEvaluator(Settings(cases=(1, 2), evaluations=8))
        cls.code = OfflineLLM().sample_solution([{"role": "user", "content": "fixture"}]).code

    def test_two_task_quotas_and_reproducible_real_scores(self):
        first = score_code(self.code, "RandomSearchMTO", self.evaluator.settings,
                           self.evaluator.baseline)
        second = score_code(self.code, "RandomSearchMTO", self.evaluator.settings,
                            self.evaluator.baseline)
        self.assertEqual(first, second)
        self.assertEqual(len(first["records"]), 2)
        self.assertTrue(np.isfinite(first["fitness"]))
        for record in first["records"]:
            self.assertEqual(record["evaluations"], [4, 4])

    def test_over_budget_cannot_reach_objective(self):
        code = self.code.replace("range(quota)", "range(quota + 1)")
        with self.assertRaises(BudgetExceeded):
            score_code(code, "RandomSearchMTO", self.evaluator.settings,
                       self.evaluator.baseline)

    def test_under_budget_is_rejected(self):
        code = self.code.replace("range(quota)", "range(quota - 1)")
        with self.assertRaisesRegex(ValueError, "exactly"):
            score_code(code, "RandomSearchMTO", self.evaluator.settings,
                       self.evaluator.baseline)

    def test_subprocess_and_feedback(self):
        solution = Solution(code=self.code, name="RandomSearchMTO")
        outcome = self.evaluator(solution)
        self.assertTrue(np.isfinite(outcome.fitness), outcome.error)
        self.assertEqual(len(outcome.get_metadata("mto")["records"]), 2)

    def test_runaway_algorithm_is_terminated(self):
        evaluator = MTOEvaluator(Settings(evaluations=4, timeout=2))
        solution = Solution(name="Runaway", code=(
            "class Runaway:\n"
            "    def __init__(self, budget, dim): pass\n"
            "    def __call__(self, tasks):\n"
            "        while True: pass\n"
        ))
        outcome = evaluator(solution)
        self.assertEqual(outcome.fitness, float("inf"))
        self.assertIn("TimeoutExpired", outcome.error)

    def test_fabricated_return_values_are_rejected(self):
        code = self.code.replace("return best_y, best_x", "return best_y * 0, best_x")
        with self.assertRaisesRegex(ValueError, "observed incumbents"):
            score_code(code, "RandomSearchMTO", self.evaluator.settings,
                       self.evaluator.baseline)


if __name__ == "__main__":
    unittest.main()
