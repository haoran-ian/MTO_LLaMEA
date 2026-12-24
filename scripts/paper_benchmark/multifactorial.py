"""Two-task MToP df73a9d8 ports. Rows are grouped by skill after selection."""
import numpy as np


def sbx(rng, a, b):
    u = rng.random(a.shape)
    beta = np.where(u <= .5, 2*u, 1/(2*(1-u))) ** (1/3)
    beta *= rng.choice([-1, 1], a.shape)
    beta[rng.random(a.shape) < .5] = 1
    step = .5 * beta * (a-b)
    return np.stack(((a+b)/2 + step, (a+b)/2 - step), axis=1)


def mutate(rng, x):
    mask = rng.random(x.shape) < 1/x.shape[-1]
    z = x[mask]
    u = rng.random(len(z))
    v = np.minimum(u, 1-u)*2
    distance = np.where(u <= .5, 1-z, z)
    delta = (v + (1-v)*distance**6)**(1/6) - 1
    x[mask] += np.where(u <= .5, delta, -delta)
    return x


def local(rng, a, b):
    pair = mutate(rng, sbx(rng, a, b))
    return np.where(rng.random(a.shape)[:, None] < .5, pair, pair[:, ::-1])


def aligned(rng, pop, pairs, transfer, same, moments):
    mean, var = moments
    n = len(pairs)
    x = pop[pairs]
    out = np.empty_like(x)
    out[same] = local(rng, *x[same].transpose(1, 0, 2))
    idx = pairs[~(transfer | same)].ravel()
    partner = (idx + rng.integers(1, n, len(idx))) % n + (idx//n)*n
    out[~(transfer | same)] = local(rng, pop[idx], pop[partner])[:, 0].reshape(-1, 2, pop.shape[1])
    task = pairs[transfer]//n
    src = x[transfer]
    mapped = mean[1-task] + (src-mean[task])*np.sqrt(var[1-task]/var[task])
    out[transfer, 0] = mutate(rng, sbx(rng, mapped[:, 0], src[:, 1])[:, 0])
    out[transfer, 1] = mutate(rng, sbx(rng, src[:, 0], mapped[:, 1])[:, 0])
    return out


def hybrid(rng, a, b, op):
    if op == 0:
        lo, hi = np.sort(rng.integers(len(a), size=2))
        child = a.copy()
        child[lo:hi+1] = b[lo:hi+1]
        return child
    if op == 1:
        return np.where(rng.random(len(a)) < .5, a, b)
    if op == 2:
        return .25*a + .75*b
    if op == 3:
        return a**.2 * b**.8
    return np.minimum(a, b) + (1.6*rng.random(len(a))-.3)*abs(a-b)


def adaptive(rng, pop, pairs, transfer, same, operators):
    x = pop[pairs]
    out = x.copy()
    out[same] = sbx(rng, *x[same].transpose(1, 0, 2))
    single = ~(same | transfer)
    out[single] = mutate(rng, x[single])
    for i in np.flatnonzero(transfer):
        a, b = x[i]
        op = rng.choice(operators[i])
        operators[i] = op
        if op == 5:
            out[i] = sbx(rng, a[None], b[None])[0]
        else:
            out[i] = hybrid(rng, a, b, op), hybrid(rng, b, a, op)
    return out


def adapt(rng, operators, parents, y, scores, history):
    known = parents >= 0
    before = y[parents[known]]
    gain = (before-scores[known])/np.maximum(before, 1e-100)
    best = np.zeros(6)
    np.maximum.at(best, operators[known], gain)
    winner = np.argmax(best if best.any() else np.bincount(history[-20:], minlength=6))
    history.append(winner)
    operators[np.flatnonzero(known)[gain < 0]] = winner
    k = (~known).sum()
    operators[~known] = np.where(rng.random(k) < .5, winner, rng.integers(6, size=k))


def evaluate(ctx, x, tasks):
    scores = np.full(len(x), np.inf)
    for t in (0, 1):
        ids = np.flatnonzero(tasks == t)[:ctx.budget//2-ctx.tasks[t].calls]
        if len(ids):
            scores[ids] = ctx.evaluate(t, x[ids])
    return scores


def diffusion(ctx, rng, pop, pairs, transfer, same, generation):
    n, d = len(pairs), pop.shape[1]
    sigma = 10.**(-rng.integers(1, 6))
    direction = rng.normal(size=(n, 1, d))
    x = pop[pairs]
    probes = np.stack((x+sigma*direction, x-sigma*direction), axis=2)
    tasks = pairs//n
    # Batch by task, then restore the original probe order on the global FE clock.
    labels = tasks.repeat(2)
    start, offset = ctx.fe, len(ctx.trace)
    s = evaluate(ctx, probes.reshape(-1, d), labels)
    active = labels[np.isfinite(s)]
    grouped = active.argsort(kind="stable")
    ctx.trace[offset:] = sorted((start+1+int(grouped[k-start-1]), t, y)
                                for k, t, y in ctx.trace[offset:])
    s = s.reshape(n, 2, 2)
    # After one task hits its quota its probes no longer supply a gradient.
    s[~np.isfinite(s)] = 0
    diff = s[:, :, 0]-s[:, :, 1]
    norm = np.linalg.norm(diff, axis=1)*np.linalg.norm(direction[:, 0], axis=1)/sigma
    scale = 0.
    for i, value in enumerate(norm):
        if value > scale:
            scale = .9*value + .1*scale
        norm[i] = scale or 1.
    step = direction * (diff/norm[:, None])[:, :, None]
    out = x-step
    cross = same | transfer
    reverse = rng.random(n) < .5
    parents = np.where(reverse[:, None, None], x[:, ::-1], x)-step
    cf = np.where(rng.random((n, d)) < .5, rng.random((n, 1)), -rng.random((n, 1)))*.6
    first = .5*((1+cf)*parents[:, 0]+(1-cf)*parents[:, 1])
    center = 1
    if generation % 2:
        groups = pop.reshape(2, n, d)
        factor = tasks[np.arange(n), rng.integers(2, size=n)]
        center = (groups.max(1)+groups.min(1))[factor]*rng.uniform(.7, 1.3, (n, 1))
    out[cross] = np.stack((first, center-first), axis=1)[cross]
    # The source advances count by two, overwriting the previous second probe pair.
    extra = np.concatenate((probes[:, 0], probes[-1:, 1]))
    factors = np.vstack((tasks, tasks[-1]))
    return out, extra.reshape(-1, d), factors.ravel()


def multifactorial(ctx, rng, n, method):
    pop = rng.random((2*n, max(ctx.dims)))
    raw = np.array([ctx.evaluate(t, pop) for t in (0, 1)])
    rank = raw.argsort(kind="stable").argsort()
    skill = rank.argmin(0)
    for t in (0, 1):
        skill[np.flatnonzero(skill == t)[n:]] = 1-t
    order = skill.argsort(kind="stable")
    pop = pop[order]
    y = raw[skill[order], order]
    operators = rng.integers(6, size=2*n)
    parents = np.full(2*n, -1)
    history = []
    moments = None
    generation = 1
    while ctx.remaining:
        generation += 1
        pairs = rng.permutation(2*n).reshape(2, n).T
        same = pairs[:, 0]//n == pairs[:, 1]//n
        rate = .7 if method == "MFEA-DGD" else .3
        transfer = ~same & (rng.random(n) < rate)
        inherited = pairs.copy()
        inherited[transfer] = pairs[transfer][np.arange(transfer.sum())[:, None],
                                             rng.integers(2, size=(transfer.sum(), 2))]
        tasks = inherited.ravel()//n
        if method == "AT-MFEA":
            groups = pop.reshape(2, n, -1)
            stats = np.array([groups.mean(1), groups.var(1, ddof=1)+1e-100])
            moments = stats if moments is None else (moments+stats)/2
            out = aligned(rng, pop, pairs, transfer, same, moments)
        elif method == "MFEA-AKT":
            ops = operators[pairs].copy(order="C")
            par = parents[pairs]
            par[transfer] = inherited[transfer]
            out = adaptive(rng, pop, pairs, transfer, same, ops)
        else:
            out, extra, factors = diffusion(ctx, rng, pop, pairs, transfer, same, generation)
        off = np.clip(out.reshape(2*n, -1), 0, 1)
        if method == "MFEA-DGD":
            off = np.vstack((off, extra))
            tasks = np.r_[tasks, factors]
        scores = evaluate(ctx, off, tasks)
        values = np.r_[y, scores]
        keep = []
        for t in (0, 1):
            ids = np.r_[np.arange(t*n, (t+1)*n), 2*n+np.flatnonzero(tasks == t)]
            keep.extend(ids[values[ids].argsort(kind="stable")[:n]])
        if method == "MFEA-AKT":
            adapt(rng, ops.ravel(), par.ravel(), y, scores, history)
            operators = np.r_[operators, ops.ravel()][keep]
            parents = np.r_[parents, par.ravel()][keep]
        pop, y = np.vstack((pop, off))[keep], values[keep]
