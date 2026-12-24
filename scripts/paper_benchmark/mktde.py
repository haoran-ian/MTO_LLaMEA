"""Two-task port of MToP MKTDE.m (Li et al., 2022)."""
import numpy as np
from .algorithms import crossover, elitist, initialize


def indices(rng, n):
    """Sample x1 locally, then x2 and x3 from both populations without replacement."""
    excluded = [np.arange(n)]
    for size in (n, 2*n, 2*n):
        draw = rng.integers(size - len(excluded), size=n)
        for blocked in np.sort(excluded, axis=0):
            draw += draw >= blocked
        excluded.append(draw)
    return excluded[1:]


def mktde(ctx, rng, n=50):
    pop, scores = initialize(ctx, rng, n)
    while ctx.remaining:
        centers = [p.mean(axis=0) for p in pop]
        count = min(n, ctx.remaining // 2)
        for t in (0, 1):
            s = 1 - t
            pool = np.vstack((pop[t], pop[s] - centers[s] + centers[t]))
            a, b, c = indices(rng, n)
            mutant = pop[t][a] + 0.5 * (pool[b] - pool[c])
            trial = crossover(rng, mutant, pop[t], 0.6)[:count].clip(0, 1)
            scores_new = ctx.evaluate(t, trial)
            pop[t], scores[t] = elitist(pop[t], scores[t], trial, scores_new)
        if ctx.remaining:
            for t in (0, 1):
                pop[t][-1] = pop[1-t][0]
                scores[t][-1] = ctx.evaluate(t, pop[t][-1:])[0]
