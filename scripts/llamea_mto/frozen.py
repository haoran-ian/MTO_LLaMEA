"""Replay the frozen AOCC-05 on the same full PFMT tasks as the paper ports."""
import csv
import fcntl
import hashlib
import json
import os
import runpy
from types import SimpleNamespace
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from scripts.paper_benchmark.audit import official_values
from scripts.paper_benchmark.runner import load_tasks, atomic_json
from .aocc import area, extrema

BASE = Path("benchmark_results")
OUT = BASE/"aocc05"
SOURCE = Path("scripts/llamea_mto/generated/aocc-05/best_algorithm.py")
SHA = "832ae7c41777c9c7d4bad2b9c4cf65804aea9db3695b6cfb953dcef81d7b977a"
REPS = ["R1", "R2", "R3", "R4", "R5"]


@lru_cache(maxsize=40)
def bounds(case, rep):
    return [extrema(t.table) for t in load_tasks(case, rep)]


def replay(job, root=OUT, optimizer=None, params=None):
    rep, case, seed = job
    folder = root/rep/f"case{case}"/f"seed{seed:03d}"
    folder.mkdir(parents=True, exist_ok=True)
    file = folder/"trace.npz"
    if not file.exists():
        tasks = load_tasks(case, rep)
        calls = [0, 0]
        best = [np.inf, np.inf]
        trace = []

        def objective(t, x):
            x = np.asarray(x)
            if calls[t] >= 50000 or x.shape != (dim,) or not np.all((0 <= x) & (x <= 1)):
                raise ValueError(job)
            task = tasks[t]
            y = float(task.table(task.decode(x[None]))[0])
            calls[t] += 1
            callbacks[t].state.evaluations = calls[t]
            if y < best[t]:
                best[t] = y
                trace.append((sum(calls), t, y))
            return y

        np.random.seed(seed)
        cls = optimizer or runpy.run_path(str(SOURCE))["BlackBoxMTO"]
        dim = max(t.dim for t in tasks)
        solver = cls(budget=100000, dim=dim, **(params or {}))
        callbacks = [lambda z: objective(0, z), lambda z: objective(1, z)]
        for task in callbacks:
            task.state = SimpleNamespace(evaluations=0)
        values, x = solver(callbacks)
        x = np.asarray(x)
        if x.shape != (2,dim) or not np.all((0 <= x) & (x <= 1)) or np.shape(values) != (2,):
            raise ValueError(job)
        if calls != [50000, 50000] or not np.allclose(values, best, rtol=0, atol=1e-9):
            raise ValueError(job)
        tmp = folder/"pending.npz"
        np.savez_compressed(tmp, improvements=trace, best_x_0=x[0,:tasks[0].dim],
                            best_x_1=x[1,:tasks[1].dim], calls=calls)
        tmp.replace(file)
    with np.load(file) as saved:
        points = saved["improvements"]
        if tuple(saved["calls"]) != (50000, 50000):
            raise ValueError(job)
    rows = []
    for t, value in enumerate(official_values(dict(case=case, representation=rep), folder)):
        history = points[points[:,1] == t][:, [0,2]]
        error = abs(history[-1,1]-value)
        if not error <= 1e-9:
            raise ValueError((job, t, error))
        rows.append(dict(rep=rep, case=case, seed=seed, task=t, FE=50000, best=value,
                         aocc=area(history.tolist(), 100000, bounds(case, rep)[t]), audit_error=error))
    return rows


def main():
    OUT.mkdir(exist_ok=True)
    lock = (OUT/".lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != SHA:
        raise ValueError("Frozen algorithm changed")
    atomic_json(OUT/"manifest.json", dict(source=str(SOURCE), sha256=SHA, seeds=list(range(32)),
                selection="R1 post hoc", FE_per_task=50000, cases=list(range(1,9)), reps=REPS))
    jobs = [(r,c,s) for s in range(32) for r in REPS for c in range(1,9)]
    failed = []
    with ProcessPoolExecutor(32) as pool, (OUT/"winner.csv").open("w") as file:
        table = csv.DictWriter(file, fieldnames="rep case seed task FE best aocc audit_error".split())
        table.writeheader()
        futures = {pool.submit(replay,j):j for j in jobs}
        for i, future in enumerate(as_completed(futures), 1):
            try:
                table.writerows(future.result())
            except Exception as exc:
                failed.append([futures[future], repr(exc)])
            if i % 8 == 0:
                file.flush()
                atomic_json(OUT/"progress.json", dict(verified=i-len(failed), total=len(jobs), failed=failed))
    if failed:
        raise SystemExit("Failed evaluations, see progress.json")
    subprocess.run([sys.executable, "-B", "-m", "scripts.llamea_mto.frozen_report"], check=True)


if __name__ == "__main__":
    main()
