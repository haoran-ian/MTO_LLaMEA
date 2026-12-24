import json
from unittest import TestCase
from unittest.mock import patch
from types import SimpleNamespace
from scripts.llamea_mto.evaluator import MTOEvaluator, Settings, improvement
from scripts.llamea_mto.llm import CerebellumLLM


class FeedbackTests(TestCase):
    def test_paired_metrics(self):
        rows = [dict(case=1, seed=1, best=[1, 4], aocc=[.1,.2]),
                dict(case=1, seed=2, best=[5, 6], aocc=[.3,.4])]
        de = {"1:1":[2,4], "1:2":[6,4]}
        self.assertEqual(improvement(rows,de), (0.,[25.,-25.]))
        de["1:2"][1] = 6
        outcome = dict(fitness=.75,records=rows)
        with patch("subprocess.run",return_value=SimpleNamespace(stdout=json.dumps(outcome))):
            for metric,loss in [("gain",-12.5),("aocc",.75)]:
                from llamea import Solution
                solution = Solution(name="Example",code="")
                MTOEvaluator(Settings(),metric,de)(solution)
                self.assertEqual(solution.fitness,loss)
                self.assertEqual(solution.get_metadata("mto")["gain"],12.5)
                self.assertNotIn("AOCC" if metric=="gain" else "DE",solution.feedback)

    def test_llm_seed_and_thinking(self):
        model = CerebellumLLM(seed=1001000)
        with patch.object(model,"_client") as client:
            create = client.return_value.__enter__.return_value.chat.completions.create
            create.return_value.choices[0].message.content="ok"
            for seed in [1001000,1001001]:
                model.query([])
                self.assertEqual(create.call_args.kwargs["seed"],seed)
                self.assertFalse(create.call_args.kwargs["extra_body"]["chat_template_kwargs"]["enable_thinking"])
