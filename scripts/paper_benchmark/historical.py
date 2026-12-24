"""Reproduce the d436dec8 differences with the same PFMT evaluator and quotas."""
import csv
import fcntl
import hashlib
import inspect
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from unittest.mock import patch

from .all_reps import ALGORITHMS, OUT as PAPER, REPS, atomic_json, evaluate, load, run_job
from . import multipopulation as mt
from .algorithms import CMAState, de

OUT = PAPER/"es_check"
VARIANTS = {"CMA-ES":"CMA-projection", "MTES-KG":"MTES-mean", "DE":"DE-strict", "MFMP":"MFMP-strict"}
# Verified source signatures of the first four seeds from the pilot.
PILOT = {"CMA-projection":"be0f8dcaa8cba2ab5db782b5adfe4d89f1e3f343b67727609c039d87e74635ef",
         "MTES-mean":"7f7f300d6d3e94ba1159569d581e4aa73919558e367841b9b2d94be094ca1745"}


def projected(ctx, rng, n):
    states = [CMAState(rng, d, n) for d in ctx.dims]
    while ctx.remaining:
        for t, state in enumerate(states):
            x = state.sample(rng).clip(0, 1)
            state.update(x, ctx.evaluate(t, x))


class MeanStart(mt.KnowledgeState):
    def __init__(self, rng, d, n):
        super().__init__(rng, d, n)
        self.mean = (self.mean + rng.random((n-1,d)).sum(0))/n


def averaged(ctx, rng, n):
    with patch.object(mt, "KnowledgeState", MeanStart):
        mt.mtes_kg(ctx, rng, n)


def strict_selection(fn, expression):
    """Apply the one-line historical operator diff to the frozen, hash-checked port."""
    source = inspect.getsource(fn)
    if source.count(expression) != 1:
        raise ValueError(fn.__name__)
    scope = vars(inspect.getmodule(fn)).copy()
    exec(source.replace(expression, expression.replace("<=", "<")), scope)
    return scope[fn.__name__]


def execute(job):
    c,r,m,s = job[:4]
    file = OUT/r/f"case{c}"/m/f"seed{s:03d}"/"result.json"
    if s < 4 and m in PILOT and file.exists() and load(file)["signature"] == PILOT[m]:
        return evaluate((*job[:-1], PILOT[m]))
    result = run_job(job)
    if result["status"] == "failed":
        raise RuntimeError(result["error"])
    return evaluate(job)


def main():
    OUT.mkdir(exist_ok=True)
    lock = (OUT/".lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    sources = load(PAPER/"manifest.json")["sources"]
    for file, digest in sources["hashes"].items():
        if hashlib.sha256(Path(__file__).with_name(file).read_bytes()).hexdigest() != digest:
            raise ValueError(file)
    ALGORITHMS.update({"CMA-projection":projected, "MTES-mean":averaged,
                       "DE-strict":strict_selection(de,"value <= y[t][:k]"),
                       "MFMP-strict":strict_selection(mt.mfmp,"values <= y[t]")})
    digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    atomic_json(OUT/"manifest.json",dict(version="d436dec8", reference="df73a9d8", variants=VARIANTS,
                 sources=sources, signature=digest, pilot=PILOT, seeds=list(range(32)), FE_per_task=50000))
    jobs = [(c,r,m,s,100000,50,OUT,digest) for s in range(32)
            for r in ("R2","R4","R3","R1","R5") for c in (2,6,8,3,1,4,5,7) for m in VARIANTS.values()]
    # Start expensive covariance runs early, interleaved with shorter jobs.
    jobs.sort(key=lambda j: j[3] - (8 if j[1]=="R2" and j[0] in (2,6,8) and j[2] in PILOT else 0))
    counts = {(r,m):[0,0,0.] for r in REPS for m in VARIANTS.values()}
    with ProcessPoolExecutor(40) as pool, (OUT/"verified.csv").open("w") as file:
        table = csv.DictWriter(file,fieldnames="rep method case seed task FE best audit_error".split())
        table.writeheader()
        futures = {pool.submit(execute,j):j for j in jobs}
        for i,future in enumerate(as_completed(futures),1):
            c,r,m,s = futures[future][:4]
            count = counts[r,m]
            try:
                pair = future.result()
            except Exception as exc:
                count[1] += 1
                print(c,r,m,s,repr(exc),flush=True)
            else:
                table.writerows(pair)
                count[0] += 1
                count[2] += sum(t["best"] for t in pair)
            if i%16 == 0:
                file.flush()
                tmp = OUT/"progress.tmp"
                with tmp.open("w") as f:
                    writer = csv.writer(f)
                    writer.writerow(["rep","method","FE_per_task","verified","failed","expected","partial_mean_best_lower"])
                    for (rep,name),(ok,fail,total) in counts.items():
                        writer.writerow([rep,name,50000,ok,fail,256,total/(2*ok) if ok else ""])
                tmp.replace(OUT/"progress.csv")
    if any(v[1] for v in counts.values()):
        raise SystemExit("Failed jobs, see progress.csv")
    subprocess.run([sys.executable,"-B","-m","scripts.paper_benchmark.historical_report"],check=True)


if __name__ == "__main__":
    main()
