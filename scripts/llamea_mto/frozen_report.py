"""Global-FE trajectory comparison of one fixed algorithm and the 11 PFMT ports."""
import csv
import sys
import json
from concurrent.futures import ProcessPoolExecutor

from .frozen import BASE, OUT, REPS, bounds
from .aocc import area
from scripts.paper_benchmark.runner import PAPER_ALGORITHMS
import numpy as np
from scipy.stats import rankdata

PAPER = BASE/"paper"
METHODS = PAPER_ALGORITHMS + ["AOCC-05"]


def read(path):
    with path.open() as file:
        return list(csv.DictReader(file))


def save(name, rows):
    path = OUT/name
    with path.with_suffix(".tmp").open("w") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    path.with_suffix(".tmp").replace(path)


def index(r):
    return REPS.index(r["rep"]), METHODS.index(r["method"]), 2*(int(r["case"])-1)+int(r["task"]), int(r["seed"])


def trajectory(job):
    folder, rep, case, method = job
    results = []
    for seed in range(32):
        with np.load(folder/rep/f"case{case}"/method/f"seed{seed:03d}"/"trace.npz") as trace:
            points = trace["improvements"]
            end = trace["checkpoints"][-1]
        if tuple(end[:3]) != (100000,50000,50000) or np.any(np.diff(points[:,0]) <= 0):
            raise ValueError(job)
        for t, limit in enumerate(bounds(case, rep)):
            history = points[points[:,1] == t][:, [0,2]]
            results.append(dict(rep=rep, method=method, case=case, seed=seed, task=t, FE=50000,
                                best=history[-1,1], aocc=area(history.tolist(),100000,limit)))
    return results


def baselines():
    archives = json.loads((PAPER/"manifest.json").read_text())["archives"]
    jobs = [(BASE/archives.get(f"{rep}/{m}", "paper"), rep, c, m)
            for rep in REPS for c in range(1,9) for m in PAPER_ALGORITHMS]
    with ProcessPoolExecutor(6) as pool:
        rows = [r for pair in pool.map(trajectory, jobs) for r in pair]
    audited = {index(r): float(r["best"]) for r in read(PAPER/"raw_results.csv")}
    for r in rows:
        if not abs(audited.pop(index(r))-r["best"]) <= 1e-9:
            raise ValueError(r)
    if audited:
        raise ValueError("Missing trajectories")
    save("baselines.csv", rows)
    return rows


def compare(x, rep, scope, weights):
    final = x[...,0].mean(-1)
    ranks = rankdata(final, axis=0).mean(1)
    auc = x[...,1].mean(1)
    aocc = auc.mean(1)
    gains = np.median(100*(1-final/final[METHODS.index("DE")]), axis=1)
    for i, method in enumerate(METHODS):
        row = dict(rep=rep, scope=scope, method=method, seeds=32, FE_per_task=50000,
                   AOCC_higher=aocc[i], AOCC_rank=rankdata(-aocc)[i],
                   DE_gain_pct_higher=gains[i], DE_gain_rank=rankdata(-gains)[i],
                   mean_final_rank_lower=ranks[i])
        delta = final[-1]-final[i]
        row.update(wins=int((delta<0).sum()), ties=int((delta==0).sum()), losses=int((delta>0).sum()))
        diff = auc[-1]-auc[i]
        gain = 100*(1-(x[-1,:,:,0]@weights)/(x[i,:,:,0]@weights))
        for key, value, samples in [("AOCC_diff", diff.mean(), diff@weights),
                                    ("direct_gain_pct", np.median(-100*delta/final[i]), np.median(gain, axis=0))]:
            row[key] = value
            row[key+"_low"], row[key+"_high"] = np.percentile(samples,[2.5,97.5])
        yield row


def load_scores(cached):
    data = np.full((5,12,16,32,2),np.nan)
    rows = read(OUT/"baselines.csv") if cached else baselines()
    for r in rows + read(OUT/"winner.csv"):
        r.setdefault("method","AOCC-05")
        cell = data[index(r)]
        if np.isfinite(cell).any() or int(r["FE"]) != 50000 or float(r.get("audit_error",0)) > 1e-9:
            raise ValueError(r)
        cell[:] = float(r["best"]), float(r["aocc"])
    if not np.isfinite(data).all():
        raise ValueError("Incomplete paired data")
    for r in read(BASE/"paired-r1/aocc-05.csv"):
        r.update(rep="R1", method="AOCC-05")
        np.testing.assert_allclose(data[index(r)], [float(r["best"]),float(r["aocc"])], rtol=0, atol=1e-9)
    return data


def summarize(data):
    weights = np.random.default_rng(42).multinomial(32,[1/32]*32,10000).T/32
    return [row for rep,x in zip(REPS,data) for scope,start in [("all",0),("unseen_pieces",8)]
            for row in compare(x[:,start:],rep,scope,weights)]


def main():
    rows = summarize(load_scores("--cached" in sys.argv))
    save("comparison.csv", rows)
    from .frozen_plot import plot
    plot(rows)


if __name__ == "__main__":
    main()
