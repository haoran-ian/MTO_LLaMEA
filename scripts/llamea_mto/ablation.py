"""Paired HPO searches and frozen transfer ablation on R1."""
import argparse
import csv
import fcntl
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from .compare import save
from .paired_test import batch
from .llm import CerebellumLLM

OUT = Path("runs/transfer-hpo")
RULES = {
    "sto": "Search independently. Never use another task's samples, results or state.",
    "free": "You decide how to search and whether to share information across tasks.",
    "mto": """Implement explicit cross-task information transfer. Include a float keyword
transfer in Space with range (0.0, 1.0). At zero, tasks must search independently.
At positive values another task's search information must influence proposals.
Choose what to transfer and how. Do not ignore the parameter.""",
}
TRAIN_DE = Path("runs/paired-r1/de.json")
METRICS = ("aocc", "gain")
RUNS = {f"hpo-{metric}-{arm}-{i:02}": (arm, metric, 1000+i)
        for i in range(1,6) for arm in RULES for metric in METRICS}


def task_prompt(text, arm):
    start, end = text.index("You decide"), text.index("Implement one class")
    text = text[:start] + RULES[arm] + "\n\n" + text[end:]
    return text.replace("budget, dim)", "budget, dim, <tunable keywords with defaults>)") + """
The example only illustrates the task API. Add 1 to 3 meaningful numeric
constructor keywords with defaults. After the code write Space: followed
by one plain Python dict mapping those keywords to (lower, upper) numeric
tuples. Use two floats for continuous ranges and two ints for integer ranges.
All settings must work. Four configurations are tested per candidate."""


def search(run):
    arm, metric, seed = RUNS[run]
    folder = OUT/run
    if folder.exists():
        return
    with (OUT/f"{run}.log").open("w") as log:
        subprocess.run([sys.executable, "-u", "-m", "scripts.llamea_mto", "--arm", arm,
                        "--metric", metric, "--de-reference", TRAIN_DE,
                        "--cases", "1", "2", "--mode", "full", "--seeds", "42", "43",
                        "--run-seed", str(seed), "--candidates", "100", "--evaluations", "2000",
                        "--request-timeout", "600", "--eval-timeout", "600", "--output", folder],
                       stdout=log, stderr=subprocess.STDOUT, check=True)


def task_means(rows):
    data = np.full((4,2,32), np.nan)
    for r in rows:
        key = int(r["case"])-5, int(r["task"]), int(r["seed"])
        if int(r["FE"]) != 50000 or not 0 <= float(r["audit_error"]) <= 1e-9 or not np.isnan(data[key]):
            raise ValueError("Invalid budget, audit or duplicate record")
        data[key] = float(r["best"])
    if not np.isfinite(data).all():
        raise ValueError("Incomplete R1 data")
    return data.mean(axis=2)


def heldout_de():
    with Path("benchmark_results/paper/raw_results.csv").open() as file:
        ref = task_means(r for r in csv.DictReader(file)
                         if r["rep"] == "R1" and r["method"] == "DE" and 5 <= int(r["case"]) <= 8)
    if np.any(ref <= 0):
        raise ValueError("Invalid DE reference")
    return ref


def validate(run, off, ref):
    folder = OUT/run
    summary = json.loads((folder/"summary.json").read_text())
    if not summary["success"] or summary["generated_candidates"] != 100:
        raise ValueError("Incomplete search")
    params = json.loads((folder/"params.json").read_text())
    if off:
        params["transfer"] = 0.
    label = run + ("-off" if off else "")
    evaluate = partial(batch, code=(folder/"best_algorithm.py").read_text(),
                       name=summary["best_name"], run=label, params=params)
    jobs = [(case, seed) for seed in range(0,32,4) for case in range(5,9)]
    with ThreadPoolExecutor(6) as pool:
        rows = [r for pair in pool.map(evaluate, jobs) for r in pair]
    save(label+".csv", rows, OUT)
    gain = np.median(100*(1-task_means(rows)/ref))
    return np.mean([r["aocc"] for r in rows]), gain, params.get("transfer","")


def contrasts(table):
    scores = {(r["feedback"], r["arm"], r["seed"]):
              np.array([r["AOCC_higher"],r["DE_gain_pct_higher"]]) for r in table}
    def delta(left, right):
        d = np.array([scores[*left, seed]-scores[*right, seed] for seed in range(1001,1006)])
        return dict(first="-".join(left), second="-".join(right), runs=5, cases="5-8",
                    FE_per_task=50000, AOCC_delta=d[:,0].mean(), AOCC_paired_SD=d[:,0].std(ddof=1),
                    gain_delta_pp=d[:,1].mean(), gain_paired_SD_pp=d[:,1].std(ddof=1))
    for metric in METRICS:
        for a,b in [("free","sto"), ("mto","free"), ("mto","off")]:
            yield delta((metric,a),(metric,b))
    for arm in (*RULES,"off"):
        yield delta(("gain",arm),("aocc",arm))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--concurrency", type=int, default=16, help="Concurrent searches (1-16)")
    args = parser.parse_args()
    if not 1 <= args.concurrency <= 16:
        parser.error("--concurrency must be between 1 and 16")
    OUT.mkdir(parents=True, exist_ok=True)
    lock = (OUT/".lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("Transfer HPO is already running")
    table = [dict(run=run+("-off" if off else ""), feedback=metric, arm="off" if off else arm,
                  seed=seed, status="pending", cases="5-8", seeds=32, FE_per_task=50000,
                  transfer="", AOCC_higher="", DE_gain_pct_higher="")
             for run,(arm,metric,seed) in RUNS.items()
             for off in ([False,True] if arm=="mto" else [False])]
    def report():
        save("comparison.csv", table, OUT)
    report()
    ref = heldout_de()
    if not args.replay and not TRAIN_DE.exists():
        TRAIN_DE.parent.mkdir(exist_ok=True)
        subprocess.run([".venv-benchmark/bin/python", "-m", "scripts.llamea_mto.de_reference", TRAIN_DE], check=True)
    if not args.replay and any(not (OUT/k).exists() for k in RUNS):
        import os
        client = CerebellumLLM(os.getenv("CEREBELLUM_BASE_URL","http://127.0.0.1:18000/v1"))
        try:
            if client.model not in client.models():
                raise RuntimeError("Model not served")
        except Exception as exc:
            for r in table:
                r["status"] = "blocked_"+type(exc).__name__
            report()
            raise SystemExit("Cerebellum unavailable") from exc
        with ThreadPoolExecutor(args.concurrency) as pool:
            list(pool.map(search, RUNS))
    for row in table:
        run = row["run"]
        try:
            row["AOCC_higher"], row["DE_gain_pct_higher"], row["transfer"] = validate(
                run.removesuffix("-off"), run.endswith("-off"), ref)
            row["status"] = "ok"
        except Exception as exc:
            row["status"] = "failed_"+type(exc).__name__
            print(run, exc, flush=True)
        report()
    if any(r["status"] != "ok" for r in table):
        raise SystemExit("Incomplete validation")
    save("contrasts.csv", list(contrasts(table)), OUT)


if __name__ == "__main__":
    main()
