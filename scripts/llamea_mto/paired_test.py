"""Offline R1 evaluation of every frozen winner, paired by search seed."""
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from .compare import METHODS, OUT as BASE, baselines, save
from .evaluator import Settings, isolated_score
from .paired import OUT as SEARCH, RUNS

OUT = Path("benchmark_results/paired-r1")


def batch(job, code, name, run, params=None):
    case, start = job
    settings = Settings(cases=(case,), mode="full", evaluations=100000,
                        seeds=list(range(start, start+4)), timeout=900)
    result = isolated_score(code, name, settings, audit=True, configs=[params] if params else None)
    return [dict(method=run, case=case, seed=r["seed"], task=t, FE=r["evaluations"][t],
                 best=r["best"][t], aocc=r["aocc"][t], audit_error=r["audit_errors"][t])
            for r in result["records"] for t in (0, 1)]


def scores(rows):
    data = np.full((8, 2, 32, 2), np.nan)
    for r in rows:
        index = int(r["case"])-1, int(r["task"]), int(r["seed"])
        if int(r["FE"]) != 50000 or np.isfinite(data[index]).any():
            raise ValueError("Invalid budget or duplicate record")
        data[index] = float(r["best"]), float(r["aocc"])
    if not np.isfinite(data).all():
        raise ValueError("Incomplete R1 results")
    return data.mean(axis=2)


def report(data, failures):
    rows = []
    for scope, start in [("unseen_pieces_5_8", 4), ("unseen_pairs_3_8", 2), ("all_1_8", 0)]:
        ref = data["DE"][start:, :, 0]
        values = {}
        for method, result in data.items():
            best, area = result[start:, :, 0], result[start:, :, 1]
            values[method] = [area.mean(), np.median(100*(1-best/ref))]
        def add(method, samples, status="ok"):
            avg = np.mean(samples, axis=0) if samples else ("", "")
            sd = np.std(samples, axis=0, ddof=1) if len(samples)>1 else ("", "")
            rows.append(dict(scope=scope, method=method, status=status, n=len(samples),
                             seeds=32, FE_per_task=50000, AOCC_higher=avg[0], AOCC_SD=sd[0],
                             DE_gain_pct_higher=avg[1], gain_SD=sd[1]))
        for method in [*METHODS, *RUNS]:
            if method in values:
                add(method, [values[method]])
            else:
                add(method, [], failures.get(method, "pending"))
        if values.keys() >= RUNS.keys():
            a, g = (np.array([values[k] for k in RUNS if k.startswith(arm)]) for arm in ("aocc", "gain"))
            for label, x in [("aocc", a), ("gain", g), ("gain_minus_aocc", g-a)]:
                add(label, x.tolist())
    save("comparison.csv", rows, OUT)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if not (BASE / "baselines.csv").exists():
        baselines()
    with (BASE / "baselines.csv").open() as file:
        reference = list(csv.DictReader(file))
    data = {m: scores(r for r in reference if r["method"] == m) for m in METHODS}
    failures = {}
    report(data, failures)
    jobs = [(case, seed) for seed in range(0, 32, 4) for case in range(1, 9)]
    for run in RUNS:
        folder = SEARCH / run
        try:
            summary = json.loads((folder / "summary.json").read_text())
            if not summary["success"] or summary["generated_candidates"] != 100:
                raise ValueError("Incomplete search")
            evaluate = partial(batch, code=(folder / "best_algorithm.py").read_text(),
                               name=summary["best_name"], run=run)
            with ThreadPoolExecutor(8) as pool:
                rows = [r for pair in pool.map(evaluate, jobs) for r in pair]
            data[run] = scores(rows)
            save(run + ".csv", rows, OUT)
        except Exception as exc:
            failures[run] = "failed:" + type(exc).__name__
            print(run, exc, flush=True)
        report(data, failures)
    if failures:
        raise SystemExit("Incomplete validation, see comparison.csv")


if __name__ == "__main__":
    main()
