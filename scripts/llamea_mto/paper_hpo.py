"""Frozen post-search PFMT benchmark with the same evaluator as AOCC-05."""
import csv
import fcntl
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

from .frozen import BASE, REPS, atomic_json, replay
import numpy as np

JOINT = "--joint" in sys.argv
PREFIX = "joint" if JOINT else "hpo"
OUT = BASE/("joint-paper" if JOINT else "hpo-paper")
SEARCH = Path("runs")/("joint" if JOINT else "transfer-hpo")
RUNS = [f"{PREFIX}-{metric}-{arm}-{i:02}" for metric in ("aocc","gain")
        for arm in ("sto","free","mto") for i in range(1,6)]
FIX = {} if JOINT else {"hpo-gain-sto-01":"guard restart at quota", "hpo-gain-mto-02":"seed default_rng"}


@lru_cache(None)
def candidate(name):
    folder = SEARCH/name.removesuffix("-off")
    code = (folder/"best_algorithm.py").read_text()
    params = json.loads((folder/"params.json").read_text())
    if name.endswith("-off"):
        params["transfer"] = 0.
    if name == "hpo-gain-sto-01":
        code = code.replace("if steps_since_improvement >=", "if evals_used < task_budget and steps_since_improvement >=")
    if name == "hpo-gain-mto-02" or (JOINT and "np.random.default_rng()" in code):
        FIX[name] = "seed default_rng"
        code = code.replace("np.random.default_rng()", "np.random.default_rng(run_seed)")
    scope = {}
    exec(compile(code, str(folder/"best_algorithm.py"), "exec"), scope)
    cls = scope[json.loads((folder/"summary.json").read_text())["best_name"]]
    return cls, params, hashlib.sha256(code.encode()).hexdigest()


def batch(job):
    name, rep, case, start = job
    cls, params, _ = candidate(name)
    rows = []
    for seed in range(start, start+4):
        cls.__call__.__globals__["run_seed"] = seed
        pair = replay((rep,case,seed), OUT/name, cls, params)
        rows.extend(dict(run=name, **row) for row in pair)
    return rows


def main():
    OUT.mkdir(exist_ok=True)
    lock = (OUT/".lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    names = RUNS+[n+"-off" for n in RUNS if "-mto-" in n and candidate(n)[1]["transfer"]]
    sources = {n: dict(params=candidate(n)[1], sha256=candidate(n)[2]) for n in names}
    manifest = dict(sources=sources, adaptations=FIX, FE_per_task=50000, seeds=list(range(32)), reps=REPS)
    path = OUT/"manifest.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError("Frozen sources changed")
    atomic_json(path, manifest)
    jobs = [(n,r,c,s) for r in REPS for s in range(0,32,4) for c in range(1,9) for n in names]
    failed = []
    with ProcessPoolExecutor(80) as pool, (OUT/"scores.csv").open("w") as file:
        table = csv.DictWriter(file, fieldnames="run rep case seed task FE best aocc audit_error".split())
        table.writeheader()
        futures = {pool.submit(batch,j):j for j in jobs}
        for i,future in enumerate(as_completed(futures),1):
            try:
                table.writerows(future.result())
            except Exception as exc:
                failed.append([futures[future],repr(exc)])
                print(failed[-1],flush=True)
            if i%16 == 0 or i == len(jobs):
                file.flush()
                atomic_json(OUT/"progress.json", dict(verified_batches=i-len(failed),total=len(jobs),failed=failed))
    if failed:
        raise SystemExit("Incomplete, see progress.json")
    from .paper_hpo_report import report
    report()


if __name__ == "__main__":
    main()
