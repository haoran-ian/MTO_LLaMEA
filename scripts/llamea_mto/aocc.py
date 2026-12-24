"""Global-FE MTO-AOCC on the full discrete fingering space."""
from itertools import permutations
import numpy as np
from scripts.paper_benchmark.objective import COUNTS, ROOT, RuleTable, Task


def extrema(table):
    # State (previous, current) suffices for all published finger transitions.
    sizes = COUNTS[table.nnotes]
    bounds = np.zeros(2)
    for hand, length in enumerate((table.nr, table.nl)):
        lo = hi = np.zeros((1, sizes[0 if hand == 0 else table.nr]))
        for i in np.flatnonzero(table.hands == hand):
            a, b = lo.shape
            cost = table.cost[i, :a if table.triple[i] else 1, :b, :sizes[table.nxt[i]]]
            lo = (lo[:, :, None] + cost).min(axis=0)
            hi = (hi[:, :, None] + cost).max(axis=0)
        bounds += np.array([lo.min(), hi.max()]) / length
    return bounds


def area(points, budget, bounds):
    """Right after each call, credit the incumbent until the next improvement."""
    if not points:
        return 0.0
    times, values = np.asarray(points).T
    low, high = bounds
    if values.min() < low - 1e-8 or values.max() > high + 1e-8:
        raise ValueError("Fitness outside DP bounds")
    utility = 1 - np.log1p(np.maximum(values-low, 0)) / np.log1p(max(high-low, 1e-12))
    return float(np.diff(times, append=budget+1) @ utility / budget)


def r3_keys(decoder):
    # Lexicographic permutation ranks encode successive draws without replacement.
    fingers = np.array(list(permutations(range(5))))
    masks = np.bitwise_or.accumulate(1 << fingers, axis=1)
    n = decoder.nnotes
    offsets = np.cumsum(n)-n
    event = np.repeat(np.arange(len(n)),n)
    digit = np.arange(n.sum())-offsets[event]
    weight = np.array([24,6,2,1,1])[digit]
    limit = 4-digit
    lookup = decoder.mask_to_key[masks]

    def decode(x):
        # The official decoder scales by event index, including zero.
        index = (np.asarray(x,dtype=np.float32)*event).astype(int)
        rank = np.add.reduceat(np.minimum(index,limit)*weight,offsets)
        return lookup[rank,n-1]

    return decode


def prepare(task):
    if task.representation == "R1":
        table = RuleTable(task, ROOT / "benchmark_results/cache")
        # R1 uses 1, 5 or 10 bins. Match the benchmark's float32 upper thresholds.
        edges = np.arange(1, 10, dtype=np.float32) / 10
        widths = 10 // COUNTS[task.nNotes]
        prev = table.prev * table.triple
        split = table.nr - 1

        def evaluate(x):
            k = np.searchsorted(edges, np.asarray(x, dtype=np.float32)) // widths
            costs = table.cost[table.index, k[prev] * table.triple, k[table.curr], k[table.nxt]]
            return float(costs[:split].sum()/table.nr + costs[split:].sum()/table.nl), 0

    else:
        decoder = Task(task, ROOT / "benchmark_results/cache")
        table = decoder.table

        decode = r3_keys(decoder) if task.representation=="R3" else None

        def evaluate(x):
            keys = decode(x)[None] if decode else decoder.decode(np.asarray(x)[None])
            return float(table(keys)[0]), 0

    task.evaluate = evaluate
    return extrema(table)
