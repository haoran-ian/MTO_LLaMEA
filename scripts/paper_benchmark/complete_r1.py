"""Complete the five archived baselines with the six remaining R1 ports."""
import csv
import fcntl
import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

from .additional import METHODS
from .runner import ALGORITHMS, ROOT, atomic_json, run_job, source_manifest

ALGORITHMS.update(METHODS)
OUT = ROOT.parent / "benchmark_results/full-r1"


def progress(counts):
    path = OUT / "progress.csv"
    with path.with_suffix(".tmp").open("w", newline="") as file:
        table = csv.writer(file)
        table.writerow(["R1_method", "FE_per_task", "completed", "failed", "total",
                        "mean_final_difficulty_active_subset_lower"])
        for name, (ok, failed, total) in counts.items():
            table.writerow([name, 50000, ok, failed, 256, total/(2*ok) if ok else ""])
    path.with_suffix(".tmp").replace(path)


def execute(job):
    result = run_job(job)
    if result["status"] == "cached":
        case, rep, name, seed = job[:4]
        path = OUT / rep / f"case{case}" / name / f"seed{seed:03d}"
        result = json.loads((path / "result.json").read_text())
    return result


def main():
    os.chdir(ROOT.parent)
    OUT.mkdir(exist_ok=True)
    lock = (OUT / ".lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    sources = source_manifest()
    for module in ("additional", "multifactorial", "multipopulation", "runner"):
        path = Path(__file__).with_name(module+".py")
        sources["port_hashes"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    config = dict(cases=list(range(1, 9)), seeds=list(range(32)), algorithms=list(METHODS),
                  population=50, evaluations_per_task=50000, representations=["R1"])
    signature = hashlib.sha256(json.dumps([config, sources], sort_keys=True).encode()).hexdigest()
    manifest = OUT / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text())["signature"] != signature:
        raise ValueError("Source or environment changed, do not mix runs")
    atomic_json(manifest, dict(signature=signature, sources=sources, config=config))
    counts = {name: [0, 0, 0.] for name in METHODS}
    progress(counts)
    jobs = [(case, "R1", name, seed, 100000, 50, str(OUT), signature)
            for seed in config["seeds"] for case in config["cases"] for name in METHODS]
    with ProcessPoolExecutor(16) as pool:
        for i, future in enumerate(as_completed([pool.submit(execute, j) for j in jobs]), 1):
            result = future.result()
            row = counts[result["algorithm"]]
            if result["status"] == "complete":
                row[0] += 1
                row[2] += sum(result["best"])
            else:
                row[1] += 1
                print(result, flush=True)
            if i % 12 == 0:
                progress(counts)
    progress(counts)
    if any(row[1] for row in counts.values()):
        raise SystemExit("Failed jobs, see progress.csv")
    subprocess.run([sys.executable, "-B", "-m", "scripts.paper_benchmark.audit", OUT], check=True)
    subprocess.run([sys.executable, "-B", "-m", "scripts.paper_benchmark.r1_report"], check=True)


if __name__ == "__main__":
    main()
