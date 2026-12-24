"""Reproduce the 11 PFMT baselines across five representations."""
import csv
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from .additional import METHODS
from .audit import official_values
from .runner import ALGORITHMS, PAPER_ALGORITHMS, ROOT, atomic_json, run_job, source_manifest

ALGORITHMS.update(METHODS)
BASE = ROOT.parent/"benchmark_results"
OUT = BASE/"paper"
REPS = ["R1", "R2", "R3", "R4", "R5"]


def load(path):
    return json.loads(path.read_text())


def archive(sources):
    """Reuse only audited 50k/task archives with matching code and environment."""
    paths = {}
    for folder in [BASE/"full-r1", *(BASE/"de-100k"/r for r in REPS)]:
        audit = folder/"incumbent_audit.json"
        if not audit.exists() or not load(audit)["success"]:
            continue
        manifest = load(folder/"manifest.json")
        old, cfg = manifest["sources"], manifest["config"]
        if cfg["evaluations_per_task"] != 50000 or cfg["population"] != 50:
            continue
        if any(old[k] != sources[k] for k in ("versions", "mtop_commit", "official_commit")):
            continue
        if any(sources["hashes"].get(Path(k).name) != v for k,v in old["port_hashes"].items()):
            continue
        for method in cfg["algorithms"]:
            paths[cfg["representations"][0], method] = (folder, manifest["signature"])
    return paths


def evaluate(job):
    case, rep, name, seed, _, _, root, signature = job
    folder = root/rep/f"case{case}"/name/f"seed{seed:03d}"
    if root == OUT:
        result = run_job(job)
        if result["status"] == "failed":
            raise RuntimeError(result["error"])
    r = load(folder/"result.json")
    if (r["signature"] != signature or r["status"] != "complete"
            or (r["case"], r["representation"], r["algorithm"], r["seed"]) != job[:4]
            or r["evaluations"] != [50000, 50000] or r["total_evaluations"] != 100000):
        raise ValueError(folder)
    values = list(official_values(r, folder))
    error = np.abs(np.array(values)-r["best"])
    if not np.all(error <= 1e-9):
        raise ValueError(f"{folder} official error {error}")
    return [dict(rep=rep, method=name, case=case, seed=seed, task=t, FE=50000,
                 best=y, audit_error=error[t]) for t,y in enumerate(values)]


def main():
    os.chdir(ROOT.parent)
    OUT.mkdir(exist_ok=True)
    lock = (OUT/".lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    sources = source_manifest()
    check = BASE/"evaluator_equivalence.json"
    if not check.exists() or not load(check)["success"] or load(check)["sources"] != sources:
        subprocess.run([sys.executable, "-B", "-m", "scripts.paper_benchmark.verify", "--output", check], check=True)
    modules = ("objective","algorithms","runner","additional","multifactorial","multipopulation","mktde")
    sources["hashes"] = {m+".py": hashlib.sha256(Path(__file__).with_name(m+".py").read_bytes()).hexdigest()
                         for m in modules}
    sources.pop("port_hashes")
    saved = archive(sources)
    signature = hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()
    manifest = OUT/"manifest.json"
    if manifest.exists() and load(manifest)["signature"] != signature:
        raise ValueError("Incompatible campaign sources")
    atomic_json(manifest, dict(signature=signature, sources=sources, seeds=list(range(32)),
                               cases=list(range(1,9)), population=50, FE_per_task=50000,
                               archives={f"{r}/{m}":str(p.relative_to(BASE)) for (r,m),(p,_) in saved.items()}))
    jobs = [(c,r,m,s,100000,50,*saved.get((r,m),(OUT,signature)))
            for s in range(32) for r in REPS for c in (2,6,8,3,1,4,5,7) for m in PAPER_ALGORITHMS]
    jobs.sort(key=lambda j: (j[6] == OUT, j[1] != "R1"))
    counts = {(r,m):[0,0,0.] for r in REPS for m in PAPER_ALGORITHMS}
    print("New jobs", sum(j[6] == OUT for j in jobs), "total", len(jobs), flush=True)
    with ProcessPoolExecutor(40) as pool, (OUT/"raw_results.csv").open("w") as file:
        pending = {pool.submit(evaluate,j):j for j in jobs}
        table = csv.DictWriter(file, fieldnames="rep method case seed task FE best audit_error".split())
        table.writeheader()
        last = 0
        for i,future in enumerate(as_completed(pending),1):
            case,rep,name,seed = pending[future][:4]
            count = counts[rep,name]
            try:
                pair = future.result()
            except Exception as exc:
                count[1] += 1
                print(rep,name,case,seed,repr(exc),flush=True)
            else:
                table.writerows(pair)
                count[0] += 1
                count[2] += sum(r["best"] for r in pair)
            if time.monotonic()-last > 15 or i == len(jobs):
                file.flush()
                last = time.monotonic()
                tmp = OUT/"progress.tmp"
                with tmp.open("w") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(["rep","method","FE_per_task","verified","failed","expected","partial_mean_best_lower"])
                    for (r,m),(ok,fail,total) in counts.items():
                        writer.writerow([r,m,50000,ok,fail,256,total/(2*ok) if ok else ""])
                tmp.replace(OUT/"progress.csv")
    subprocess.run([sys.executable, "-B", "-m", "scripts.paper_benchmark.paper_report"], check=True)


if __name__ == "__main__":
    main()
