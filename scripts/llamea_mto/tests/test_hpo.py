"""Fixed-response HPO integration check. Not evidence of search performance."""
import json
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from scripts.llamea_mto.ablation import RULES, OUT, save
from scripts.llamea_mto.evaluator import MTOEvaluator, Settings, select_trial
from scripts.llamea_mto.llm import CerebellumLLM, OfflineLLM


class HPOTest(TestCase):
    def test_paired_search(self):
        client = CerebellumLLM()
        example = OfflineLLM().query([])
        rows = []
        for arm in RULES:
            key = "transfer" if arm == "mto" else "scale"
            response = example.replace("budget, dim):", f"budget, dim, {key}=0.5):")
            response = response.replace("self.dim = dim", f"self.dim = dim\n        self.p = {key}")
            if arm == "mto":
                response = response.replace("y = task(x)", """if i and self.p > 0:
                    x = (1-self.p)*x + self.p*best_x[0]
                y = task(x)""")
            else:
                response = response.replace("x = np.random", "x = self.p * np.random")
            response += f"\nSpace: {{'{key}': (0.0, 1.0)}}"
            with patch.object(client, "query", return_value=response):
                solution = client.sample_solution([], HPO=True)
            de = json.loads(Path("runs/paired-r1/de.json").read_text())["best"]
            settings = Settings(cases=(1,2), mode="full", seeds=(42,43), evaluations=2000, timeout=600)
            for metric in ("aocc","gain"):
                result = MTOEvaluator(settings, metric, de, arm, 1001)(solution)
                self.assertFalse(result.error, result.error)
                data = result.get_metadata("mto")
                self.assertEqual(len(data["trials"]), 4)
                self.assertEqual(data[metric], max(t[metric] for t in data["trials"]))
                if arm == "mto":
                    self.assertEqual(data["trials"][0]["params"]["transfer"], 0.)
                for t in data["trials"]:
                    rows.append(dict(fixture=arm, feedback=metric, cases="R1-full-1-2", seeds="42 43",
                                     FE_per_task=1000, params=t["params"], selected=t["params"]==data["params"],
                                     AOCC_higher=t["aocc"], DE_gain_pct_higher=t["gain"]))
        OUT.mkdir(parents=True, exist_ok=True)
        save("offline_check.csv", rows, OUT)

    def test_conflicting_objectives(self):
        trials = [dict(params=i, fitness=loss, records=[dict(case=1, seed=42, best=[v,v])])
                  for i,(loss,v) in enumerate([(.1,12),(.3,8)])]
        de = {"1:42":[10,10]}
        self.assertEqual(select_trial(trials,"aocc",de)["params"], 0)
        self.assertEqual(select_trial(trials,"gain",de)["params"], 1)
