import unittest
import numpy as np
from .additional import METHODS
from .multipopulation import migrants
from .algorithms import donors, crossover
from .mktde import indices
from .runner import Context, ALGORITHMS


class Quadratic:
    def __init__(self,dim,target):
        self.dim,self.target=dim,target
        self.calls=0;self.best=np.inf;self.best_x=None
    def evaluate(self,x):
        x=np.clip(x[:,:self.dim],0,1)
        y=np.square(x-self.target).sum(axis=1)
        self.calls+=len(x)
        j=int(np.argmin(y))
        if y[j]<self.best:self.best,self.best_x=float(y[j]),x[j].copy()
        return y


class PortTests(unittest.TestCase):
    def test_population_algorithms_budget_incumbents_and_replay(self):
        for name,algorithm in (ALGORITHMS | METHODS).items():
            with self.subTest(algorithm=name):
                results=[]
                for _ in range(2):
                    ctx=Context([Quadratic(5,.25),Quadratic(7,.75)],1000)
                    algorithm(ctx,np.random.default_rng(42),10)
                    self.assertEqual(ctx.fe,1000)
                    self.assertTrue(np.all(np.diff([r[0] for r in ctx.trace]) > 0))
                    self.assertEqual([t.calls for t in ctx.tasks],[500,500])
                    for t in ctx.tasks:
                        self.assertAlmostEqual(t.best,float(np.square(t.best_x-t.target).sum()))
                    self.assertTrue(all(np.isfinite(t.best) for t in ctx.tasks))
                    results.append([t.best for t in ctx.tasks])
                self.assertEqual(results[0],results[1])

    def test_migrant_ranking_matches_full_covariance(self):
        from scipy.stats import multivariate_normal
        rng = np.random.default_rng(42)
        x, other = rng.random((2, 50, 8))
        points = np.unique(other, axis=0)
        pdf = multivariate_normal.pdf(points, x.mean(0), np.cov(x.T)+1e-5*np.eye(8))
        for fraction in (0, .1, 1):
            cutoff = np.sort(pdf)[-int(50*fraction)] if fraction else pdf[0]
            np.testing.assert_array_equal(migrants(x, other, fraction), points[pdf >= cutoff])

    def test_donors_exclude_target_and_are_distinct(self):
        for n in (4,10,50):
            a=donors(np.random.default_rng(2),n)
            self.assertTrue(np.all(a!=np.arange(n)[:,None]))
            self.assertTrue(all(len(set(row))==3 for row in a))

    def test_mktde_pool_and_elite_budget(self):
        rng = np.random.default_rng(42)
        a,b,c = indices(rng,50)
        self.assertTrue(np.all(a < 50) and np.all(b < 100) and np.all(c < 100))
        self.assertTrue(all(len(set(row)) == 4 for row in zip(range(50),a,b,c)))
        ctx=Context([Quadratic(5,.25),Quadratic(7,.75)],100000)
        ALGORITHMS['MKTDE'](ctx,rng,50)
        self.assertEqual([t.calls for t in ctx.tasks], [50000,50000])
        self.assertEqual(len(ctx.records), 2 + 979*4 + 2)

    def test_de_zero_crossover_keeps_one_mutant_coordinate(self):
        child=crossover(np.random.default_rng(0),np.ones((50,17)),np.zeros((50,17)),0)
        np.testing.assert_array_equal(child.sum(axis=1),np.ones(50))


if __name__=='__main__':unittest.main()


class HistoricalSelection(unittest.TestCase):
    def test_equal_fitness_retains_parents_only_with_strict_selection(self):
        from .historical import de, mt, strict_selection

        for fn, expr in [(de, "value <= y[t][:k]"), (mt.mfmp, "values <= y[t]")]:
            for algorithm in (fn, strict_selection(fn, expr)):
                ctx = Context([Quadratic(5, 0), Quadratic(5, 0)], 40)
                populations = []

                def flat(task, x):
                    populations.append((x, x.copy()))
                    ctx.fe += len(x)
                    return np.ones(len(x))

                ctx.evaluate = flat
                algorithm(ctx, np.random.default_rng(42), 10)
                for parents, initial in populations[:2]:
                    self.assertEqual(np.array_equal(parents, initial), algorithm is not fn)
