"""Five paired (1+1) searches per feedback metric."""
import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

OUT = Path("runs/paired-r1")
RUNS = {f"{arm}-{i:02}": (arm, 1000+i) for i in range(1, 6) for arm in ("aocc", "gain")}
BUDGET = 100


def report(active):
    temp = OUT / f".progress-{os.getpid()}"
    with temp.open("w", newline="") as file:
        table = csv.writer(file)
        table.writerow(["run", "seed", "status", "attempts", "valid", "best_generation",
                        "R1_full_cases_1_2_FE_per_task", "AOCC_higher", "DE_gain_pct_higher"])
        for name, (_, seed) in RUNS.items():
            folder = OUT / name
            records = []
            for path in folder.glob("exp-*/log.jsonl"):
                for line in path.read_text().splitlines(keepends=True):
                    if line.endswith("\n"):
                        records.append(json.loads(line))
            valid = [(i, r["metadata"]["mto"]) for i, r in enumerate(records, 1)
                     if (r.get("metadata") or {}).get("mto")]
            gen, best = min(valid, key=lambda x: x[1]["fitness"], default=("", {}))
            status = "running" if name in active else "incomplete"
            if (folder / "best_algorithm.py").is_file() and len(records) == BUDGET:
                status = "complete"
            table.writerow([name, seed, status, len(records), len(valid), gen, 1000,
                            best.get("aocc"), best.get("gain")])
    temp.replace(OUT / "progress.csv")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    lock = (OUT / ".lock").open("a")
    if args.report:
        report({p.stem for p in OUT.glob("*.log") if (OUT / p.stem).exists()
                and not (OUT / p.stem / "summary.json").exists()} if (OUT / "running").exists() else set())
        return
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if not os.getenv("VLLM_API_KEY"):
        raise SystemExit("Set VLLM_API_KEY")
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      PYTHONDONTWRITEBYTECODE="1")
    ref = OUT / "de.json"
    if not ref.exists():
        subprocess.run([".venv-benchmark/bin/python", "-m", "scripts.llamea_mto.de_reference", ref], check=True)
    jobs = {}
    for name, (arm, seed) in RUNS.items():
        folder = OUT / name
        if folder.exists():
            continue
        cmd = [sys.executable, "-u", "-m", "scripts.llamea_mto", "--metric", arm,
               "--candidates", str(BUDGET), "--cases", "1", "2", "--mode", "full",
               "--evaluations", "2000", "--seeds", "42", "43", "--run-seed", str(seed),
               "--request-timeout", "600", "--eval-timeout", "180", "--de-reference", ref,
               "--output", folder]
        with (OUT / f"{name}.log").open("a") as log:
            jobs[name] = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    (OUT / "running").write_text(str(os.getpid()))
    while True:
        active = {name for name, job in jobs.items() if job.poll() is None}
        report(active)
        if not active:
            break
        time.sleep(20)
    (OUT / "running").unlink()
    if any(not (OUT / name / "best_algorithm.py").exists() for name in RUNS):
        raise SystemExit("Incomplete searches, see progress.csv and run logs")
    subprocess.run([sys.executable, "-m", "scripts.llamea_mto.paired_test"], check=True)


if __name__ == "__main__":
    main()
