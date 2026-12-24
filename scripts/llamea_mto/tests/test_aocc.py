import itertools
import unittest
from types import SimpleNamespace
import numpy as np
from scripts.llamea_mto.aocc import area, extrema
from scripts.llamea_mto.evaluator import Settings, score_code
from pathlib import Path


class AreaTests(unittest.TestCase):
    def test_global_clock(self):
        # The second task waits through FE 1, then holds its optimum for 3 steps.
        self.assertEqual(area([(2, 0)], 4, (0, 3)), .75)
        self.assertEqual(area([(1, 3), (2, 1), (4, 0)], 4, (0, 3)), .5)
        self.assertEqual(area([], 4, (0, 3)), 0)

    def test_dp_matches_enumeration(self):
        costs = np.random.default_rng(42).integers(50, size=(3,5,5,5))
        table = SimpleNamespace(nnotes=np.ones(5,dtype=int), nr=3, nl=2, cost=costs,
                                hands=np.array([0,0,1]), triple=[False,True,False], nxt=[1,2,4])
        scores = [(costs[0,0,a,b]+costs[1,a,b,c])/3 + costs[2,0,d,e]/2
                  for a,b,c,d,e in itertools.product(range(5),repeat=5)]
        np.testing.assert_allclose(extrema(table), [min(scores),max(scores)])

    def test_real_task_metric(self):
        path = Path(__file__).parents[1] / 'prompts/example.txt'
        code = path.read_text().split('```python')[1].split('```')[0]
        result = score_code(code,'RandomSearchMTO',Settings(mode='full',cases=range(1,9)),audit=True)
        self.assertAlmostEqual(result['fitness'],1-np.mean([r['aocc'] for r in result['records']]))
        self.assertTrue(0 < result['fitness'] < 1)
