"""Equation-level checks against MToP df73a9d8, without MATLAB RNG assumptions."""
from unittest import TestCase
import numpy as np
from .algorithms import CMAState
from .multipopulation import KnowledgeState


class ESUpdates(TestCase):
    def test_rank_paths_and_covariance(self):
        for cls in (CMAState, KnowledgeState):
            rng = np.random.default_rng(42)
            state = cls(rng, 6, 10)
            count = 10 if cls is CMAState else 12
            for gen in range(1, 7):
                x = state.sample(rng)
                if count == 12:
                    x = np.vstack((x, rng.random((2,6))))
                y = np.square(x.clip(0,1)-.2).sum(1)*100
                if count == 10:
                    def key(i):
                        return y[i]+max(1,max(abs(y)))*sum((v-min(1,max(0,v)))**2 for v in x[i])
                    age = gen
                else:
                    def key(i):
                        return sum((v-min(1.05,max(-.05,v)))**2 for v in x[i]), y[i]
                    age = np.ceil((gen*24-10)/20)+1
                elite = x[sorted(range(count), key=key)[:5]]
                mean = np.average(elite, axis=0, weights=state.w)
                step = (mean-state.mean)/state.sigma
                z = state.B@np.diag(1/state.D)@state.B.T@step
                cs, cc = state.cs, state.cc
                ps = (1-cs)*state.ps+np.sqrt(cs*(2-cs)*state.eff)*z
                length = np.linalg.norm(ps)/state.chi
                h = length/np.sqrt(1-(1-cs)**(2*age)) < 1.4+2/7
                pc = (1-cc)*state.pc+h*np.sqrt(cc*(2-cc)*state.eff)*step
                art = (elite-state.mean).T/state.sigma
                cov = (1-state.c1-state.cmu)*state.C+state.cmu*art@np.diag(state.w)@art.T
                cov += state.c1*(np.outer(pc,pc)+(not h)*cc*(2-cc)*state.C)
                sigma = state.sigma*np.exp(cs/state.damp*(length-1))
                if count == 10:
                    state.update(x,y)
                else:
                    state.learn(x,y,gen,gen*24,1)
                for k, expected in dict(mean=mean,ps=ps,pc=pc,C=cov,sigma=sigma).items():
                    np.testing.assert_allclose(getattr(state,k), expected, atol=1e-12,rtol=1e-12)

    def test_transfer_count(self):
        rng = np.random.default_rng(42)
        state = KnowledgeState(rng, 6, 10)
        for i, expected in enumerate([1,0,1,2], 1):
            count = 10+state.tau
            state.attempts = state.tau*49
            state.successes = state.attempts if i==4 else 0
            state.learn(rng.random((count,6)), np.arange(count), i*50, i*1000, 0)
            self.assertEqual(state.tau,expected)
