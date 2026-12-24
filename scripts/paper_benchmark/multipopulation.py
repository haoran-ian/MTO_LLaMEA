"""Paired R1 population algorithms adapted from MToP df73a9d8."""
import numpy as np
from scipy.linalg import cho_factor, cho_solve

from .algorithms import CMAState, crossover, initialize
from .multifactorial import local


def migrants(children, other, fraction):
    """Gaussian density with covariance 1e-5 I + U.T U via the matrix inversion lemma."""
    count, dim = children.shape
    mean = children.mean(0)
    u = (children-mean)/np.sqrt(count-1)
    ridge = 1e-5
    factor = cho_factor(u@u.T + ridge*np.eye(count))
    logdet = (dim-count)*np.log(ridge) + 2*np.log(factor[0].diagonal()).sum()
    points = np.unique(other, axis=0)
    x = points-mean
    proj = u@x.T
    dist = ((x*x).sum(1)-(proj*cho_solve(factor, proj)).sum(0))/ridge
    # Match mvnpdf including tied zeros from floating-point underflow.
    with np.errstate(over="ignore"):
        density = np.exp(-.5*(dist+logdet+dim*np.log(2*np.pi)))
    threshold = np.sort(density)[-int(np.ceil(len(x)*fraction))] if fraction else density[0]
    return points[density >= threshold]


def mtea_ad(ctx, rng, n):
    pop, y = initialize(ctx, rng, n)
    epsilon = [0., 0.]
    while ctx.remaining:
        for t in (0, 1):
            left = ctx.budget//2-ctx.tasks[t].calls
            if not left:
                continue
            a, b = pop[t][rng.permutation(n)].reshape(2, n//2, -1)
            off = np.clip(local(rng, a, b).reshape(n, -1), 0, 1)
            if rng.random() < .1 and left > n:
                off = np.vstack((off, migrants(off, pop[1-t], epsilon[t])))
            off = off[:left]
            values = np.r_[y[t], ctx.evaluate(t, off)]
            keep = values.argsort(kind="stable")[:n]
            if len(off) > n:
                epsilon[t] = np.sum(keep >= 2*n)/(len(off)-n)
            pop[t], y[t] = np.vstack((pop[t], off))[keep], values[keep]


def distinct(rng, size, *exclude):
    out = rng.integers(size, size=len(exclude[0]))
    while True:
        bad = np.any(out == np.array(exclude), axis=0)
        if not bad.any():
            return out
        out[bad] = rng.integers(size, size=bad.sum())


def mfmp(ctx, rng, n):
    pop, y = initialize(ctx, rng, n)
    archive = [x[:0] for x in pop]
    memory = np.full((2, 100, 2), .5)
    rmp = np.full(2, .5)
    slot = 0

    def store(t, old):
        pool = np.vstack((archive[t], old))
        archive[t] = pool[rng.choice(len(pool), n, replace=False)] if len(pool) > n else pool

    while ctx.remaining:
        for t, x in enumerate(pop):
            size = len(x)
            center, cr = memory[t, rng.integers(100, size=size)].T
            f = center + .1*rng.standard_cauchy(size)
            while (f <= 0).any():
                bad = f <= 0
                f[bad] = center[bad] + .1*rng.standard_cauchy(bad.sum())
            f = np.minimum(f, 1)
            cr = np.clip(rng.normal(cr, .1), 0, 1)
            flag = rng.random(size) < rmp[t]
            mutant = x.copy()
            for source in (t, 1-t):
                rows = np.flatnonzero(flag == (source != t))
                p = pop[source]
                pool = np.vstack((p, archive[source]))
                top = y[source].argsort(kind="stable")[:max(1, int(.1*size+.5))]
                best = rng.choice(top, len(rows))
                avoid = rows if source == t else best
                i = distinct(rng, size, best, avoid)
                j = distinct(rng, len(pool), best, avoid, i)
                mutant[rows] += f[rows, None]*(p[best]-x[rows]+p[i]-pool[j])
            off = crossover(rng, mutant, x, cr[:, None])
            off = np.where(off < 0, x/2, np.where(off > 1, (1+x)/2, off))
            values = ctx.evaluate(t, off)
            replace = values <= y[t]
            gain = np.maximum(y[t]-values, 0)
            if gain.sum():
                memory[t, slot] = (gain@f**2/(gain@f), gain@cr/gain.sum())
            else:
                memory[t, slot] = memory[t, slot-1]
            store(t, x[replace])
            x[replace], y[t][replace] = off[replace], values[replace]
            rate = replace.mean()
            if rate < .2:
                success = replace[flag].mean() if flag.any() else 1-rate
                rmp[t] = np.clip(rmp[t]+.3*(success-float(success <= rate)), 0, 1)
        slot = (slot+1) % 100
        if len(pop[0]) == n and ctx.fe >= .25*ctx.budget:
            for t in (0, 1):
                order = y[t].argsort(kind="stable")
                store(t, pop[t][order[n//2:]])
                keep = order[:n//2]
                pop[t], y[t] = pop[t][keep], y[t][keep]


class KnowledgeState(CMAState):
    tau = 2
    successes = attempts = 0

    def external(self, rng, other, radius, generation):
        if generation == 1:
            return self.mean+self.sigma*(self.B@(self.D*rng.normal(size=self.d)))
        if rng.random() < .5:
            x = other.mean+other.sigma*(other.B@(other.D*rng.normal(size=self.d)))
            vec = x-self.mean
            return self.mean+vec*min(1., radius/max(np.linalg.norm(vec), 1e-100))
        sample = np.delete(other.elite, rng.integers(self.mu), axis=0).mean(0)
        vec = (sample-other.mean)/other.sigma
        return self.mean+self.sigma*(self.B@(self.D*(other.B.T@(vec/other.D))))

    def learn(self, x, y, generation, fe, t):
        penalty = np.square(x-np.clip(x, -.05, 1.05)).sum(1)
        rank = np.lexsort((y, penalty))[:self.mu]
        self.elite = x[rank]
        self.attempts += self.tau
        self.successes += (rank >= self.n).sum()
        if generation % 50 == 0:
            up = not self.attempts or self.successes > .5*self.attempts
            self.tau = min(2, self.tau+1) if up else max(0, self.tau-1)
            self.attempts = self.successes = 0
        old = self.mean
        self.mean = self.w@self.elite
        shift = (self.mean-old)/self.sigma
        self.ps = (1-self.cs)*self.ps + np.sqrt(self.cs*(2-self.cs)*self.eff)*(self.inv@shift)
        clock = fe-self.n*t
        age = np.ceil(clock/(2*self.n))+1
        length = np.linalg.norm(self.ps)
        h = length/np.sqrt(1-(1-self.cs)**(2*age)) < (1.4+2/(self.d+1))*self.chi
        self.pc = (1-self.cc)*self.pc + h*np.sqrt(self.cc*(2-self.cc)*self.eff)*shift
        art = (self.elite-old)/self.sigma
        delta = (1-float(h))*self.cc*(2-self.cc)
        self.C *= 1-self.c1-self.cmu+self.c1*delta
        self.C += self.c1*np.outer(self.pc, self.pc)+self.cmu*((art.T*self.w)@art)
        self.sigma *= np.exp(self.cs/self.damp*(length/self.chi-1))
        if clock-self.eigen_fe > 2*self.n/(self.c1+self.cmu)/self.d/10:
            self.eigen_fe = fe
            self.C = np.triu(self.C)+np.triu(self.C, 1).T
            eigen, self.B = np.linalg.eigh(self.C)
            if eigen.min() <= 0:
                self.ps.fill(0)
                self.pc.fill(0)
                self.B, self.C = np.eye(self.d), np.eye(self.d)
                self.D.fill(1)
                self.sigma = np.clip(2*self.sigma, .01, .3)
            else:
                self.D = np.sqrt(eigen)
            self.inv = (self.B/self.D)@self.B.T


def mtes_kg(ctx, rng, n):
    states = [KnowledgeState(rng, max(ctx.dims), n) for _ in ctx.tasks]
    previous = np.empty((0, max(ctx.dims)))
    generation = 0
    while ctx.remaining:
        generation += 1
        samples = []
        for t, state in enumerate(states):
            x = state.sample(rng)
            # MToP trims the last task only. Task 1 retains old external slots.
            if t == 0:
                x = np.vstack((x, previous))
            radius = np.linalg.norm(x-state.mean, axis=1).mean()
            extra = [state.external(rng, states[1-t], radius, generation) for _ in range(state.tau)]
            x = np.vstack([x[:n], *extra, x[n+state.tau:]])
            if t == 0:
                previous = x[n:]
            samples.append(x)
        for t, x in enumerate(samples):
            left = ctx.budget//2-ctx.tasks[t].calls
            if left:
                y = ctx.evaluate(t, x[:left])
                if len(y) == len(x):
                    states[t].learn(x, y, generation, ctx.fe, t)
