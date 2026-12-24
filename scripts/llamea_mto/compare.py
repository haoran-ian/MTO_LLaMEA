"""Re-score the R1 benchmark trajectories and the frozen winner on a common clock."""
import csv
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import numpy as np
from .aocc import area, prepare
from .evaluator import Settings, new_tasks, score_code

BASE = Path("benchmark_results")
RUN = Path("runs/aocc-r1-scalable")
OUT = BASE / "aocc-r1"
METHODS = ["GA", "DE", "CMA-ES", "BLKT-DE", "MKTDE"]
BUDGET = 100000


def save(name, rows, folder=OUT):
    path = folder / name
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


@lru_cache(maxsize=8)
def limits(case):
    return [prepare(p.task) for p in new_tasks(Settings(mode="full"), case)]


def archived(job):
    case, seed, method = job
    root = BASE / ("de-100k/R1" if method == "MKTDE" else "python-r1-first-four")
    path = root / "R1" / f"case{case}" / method / f"seed{seed:03d}"
    with np.load(path / "trace.npz") as trace:
        x = trace["improvements"]
        check = trace["checkpoints"]
    end = check[np.searchsorted(check[:, 0], BUDGET)]
    if tuple(end[:3]) != (BUDGET, 50000, 50000):
        raise ValueError(path)
    rows = []
    for t, bound in enumerate(limits(case)):
        points = x[(x[:, 0] <= BUDGET) & (x[:, 1] == t)][:, [0,2]].tolist()
        if points[-1][1] != end[3+t]:
            raise ValueError(path)
        rows.append(dict(method=method, case=case, seed=seed, task=t, FE=50000,
                         best=end[3+t], aocc=area(points, BUDGET, bound)))
    return rows


def baselines():
    OUT.mkdir(exist_ok=True)
    for folder in ("de-100k/R1", "python-r1-first-four"):
        audit = json.loads((BASE / folder / "incumbent_audit.json").read_text())
        if not audit["success"]:
            raise ValueError(folder)
    jobs = [(c,s,m) for c in range(1,9) for s in range(32) for m in METHODS]
    with ProcessPoolExecutor(8) as pool:
        rows = [r for pair in pool.map(archived,jobs,chunksize=8) for r in pair]
    save("baselines.csv", rows)
    print("Validated baseline rows",len(rows),flush=True)


def evaluate_winner(job):
    case, start, name, code = job
    settings = Settings(cases=(case,), mode="full", evaluations=BUDGET, seeds=range(start,start+4))
    result = score_code(code, name, settings, audit=True)
    return [dict(method=name, case=case, seed=r["seed"], task=t, FE=r["evaluations"][t],
                 best=r["best"][t], aocc=r["aocc"][t], audit_error=r["audit_errors"][t]) for r in result["records"] for t in (0,1)]


def report(rows, names):
    # Equal weight per task instance. Pair bootstrap draws across methods and cases.
    data = np.full((len(names), 8, 2, 32, 2), np.nan)
    for r in rows:
        key = names.index(r["method"]), int(r["case"])-1, int(r["task"]), int(r["seed"])
        if int(r["FE"]) != 50000 or np.isfinite(data[key]).any():
            raise ValueError(f"Budget or duplicate mismatch: {key}")
        data[key] = float(r["best"]), float(r["aocc"])
    if not np.isfinite(data).all():
        raise ValueError("Missing or invalid matched results")
    weights = np.random.default_rng(42).multinomial(32, [1/32]*32, size=10000)/32
    summary, tasks = [], []
    for i,name in enumerate(names):
        for c in range(8):
            for t in range(2):
                score, area_values = data[i,c,t].T
                tasks.append(dict(method=name,case=c+1,task=t,seeds=32,FE=50000,
                                  best_mean=score.mean(),best_SD=score.std(ddof=1),
                                  aocc_mean=area_values.mean(),aocc_SD=area_values.std(ddof=1)))
    for scope,first in [("all_1_8",0),("unseen_pairs_3_8",2),("unseen_pieces_5_8",4)]:
        final = data[:,first:,:,:,0].mean(axis=-1)
        scores = data[:,first:,:,:,1].mean(axis=(1,2))
        ranks = 0.5 + (final[:,None] > final).sum(axis=1) + 0.5*(final[:,None] == final).sum(axis=1)
        for i,name in enumerate(names):
            gains = 100*(1-final[i]/final[names.index("DE")])
            diff = scores[-1]-scores[i]
            lo,hi = np.percentile(weights @ diff,[2.5,97.5])
            summary.append(dict(scope=scope,method=name,seeds=32,FE_per_task=50000,
                                AOCC=scores[i].mean(),AOCC_seed_SD=scores[i].std(ddof=1),
                                final_mean_rank=ranks[i].mean(),median_gain_vs_DE_pct=np.median(gains),
                                winner_minus_method_AOCC=diff.mean(),low=lo,high=hi,
                                winner_final_wins=int((final[-1]<final[i]).sum()),
                                winner_final_ties=int((final[-1]==final[i]).sum()),
                                winner_final_losses=int((final[-1]>final[i]).sum())))
    save("task_statistics.csv",tasks)
    save("comparison.csv",summary)
    print((OUT/"comparison.csv").read_text())


def main():
    os.environ.pop("VLLM_API_KEY",None)
    result = json.loads((RUN/"summary.json").read_text())
    name = result["best_name"]
    code = (RUN/"best_algorithm.py").read_text()
    if not result["success"] or name in METHODS:
        raise ValueError("Expected a valid generated algorithm with a distinct name")
    OUT.mkdir(exist_ok=True)
    (OUT/"manifest.json").write_text(json.dumps(dict(
        source=str(RUN), winner=name, sha256=hashlib.sha256(code.encode()).hexdigest(),
        budgets=[50000,50000], seeds=list(range(32)), representation="R1",
        selection_cases=[1,2], selection_seeds=[42,43], metric="global FE log-gap AOCC"
    ), indent=2))
    baselines()
    jobs = [(c,s,name,code) for s in range(0,32,4) for c in range(1,9)]
    with ProcessPoolExecutor(16) as pool:
        rows = []
        for batch in pool.map(evaluate_winner,jobs):
            rows.extend(batch)
            print("Verified winner task results",len(rows),"/ 512",flush=True)
    save("winner.csv",rows)
    with (OUT/"baselines.csv").open() as file:
        report(list(csv.DictReader(file))+rows, METHODS+[name])


if __name__ == "__main__":
    main()
