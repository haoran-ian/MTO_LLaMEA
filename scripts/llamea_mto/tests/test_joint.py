"""Small fixed-response check for joint HPO on all 40 PFMT pairs."""
from pathlib import Path
from unittest import TestCase

import numpy as np
from scripts.llamea_mto.compare import save
from scripts.llamea_mto.evaluator import REPS, Settings, isolated_score, improvement, select_trial


class JointFeedback(TestCase):
    def test_pooling(self):
        rows = [dict(rep=r,case=1,seed=s,best=[i+1, 2*(i+1)])
                for i,r in enumerate(REPS) for s in (42,43)]
        refs = {r:{f"1:{s}":[i+1,i+1] for s in (42,43)} for i,r in enumerate(REPS)}
        gain, tasks = improvement(rows,refs)
        self.assertEqual(tasks,[0.,-100.]*5)
        self.assertEqual(gain,-50.)
        trials = [dict(params=i,fitness=loss,records=[dict(t,best=np.multiply(t["best"],k)) for t in rows])
                  for i,(loss,k) in enumerate([(.1,2),(.2,1)])]
        self.assertEqual(select_trial(trials,"aocc",refs)["params"],0)
        self.assertEqual(select_trial(trials,"gain",refs)["params"],1)

    def test_all_pairs(self):
        text = (Path(__file__).parents[1]/"prompts/example.txt").read_text()
        code = text.split("```python")[1].split("```")[0]
        settings = Settings(tuple(range(1,9)),"ALL","full",20,(42,43),600)
        result = isolated_score(code,"RandomSearchMTO",settings,audit=True,configs=[{},{}],pair_workers=4)
        control = isolated_score(code,"RandomSearchMTO",settings,audit=True,configs=[{},{}],pair_workers=0)
        self.assertEqual(result,control)
        records = result["records"]
        self.assertEqual(len(records),80)
        self.assertEqual(len({(r["rep"],r["case"],r["seed"]) for r in records}),80)
        self.assertEqual(result["trials"][0],result["trials"][1])
        self.assertAlmostEqual(1-result["fitness"],np.mean([r["aocc"] for r in records]))
        rows = []
        for r in records:
            self.assertEqual(r["evaluations"],[10,10])
            rows.append(dict(rep=r["rep"],case=r["case"],seed=r["seed"],FE_per_task=10,
                             AOCC_higher=np.mean(r["aocc"]),max_audit_error=max(r["audit_errors"])))
        folder = Path("benchmark_results/representation-search")
        folder.mkdir(exist_ok=True,parents=True)
        save("offline_check.csv",rows,folder)
