"""One R1–R5 feedback per candidate. Run from the project root."""
import argparse
import fcntl
import json
import os
import select
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path

from .ablation import RUNS, CerebellumLLM, save

OUT = Path("runs/joint")
REF = Path("benchmark_results/representation-search/de-ALL.json")
JOBS = {name.replace("hpo-", "joint-"): args for name,args in RUNS.items()}
JOBS["joint-aocc-free-05"] = ("free", "aocc", 1006)  # Replacement after 0 valid candidates.


def active_searches():
    """Find existing project workers after a scheduler restart."""
    active = {}
    slots = set()
    folders = {(OUT/key).resolve():key for key in JOBS}
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            if proc.stat().st_uid != os.getuid():
                continue
            args = (proc/"cmdline").read_bytes().split(b"\0")
            if b"scripts.llamea_mto" not in args or b"--output" not in args:
                continue
            name = folders.get((proc/"cwd").resolve())
            if name:
                if name in active:
                    raise RuntimeError(f"Duplicate search {name}")
                for item in (proc/"environ").read_bytes().split(b"\0"):
                    if item.startswith(b"PFMT_SLOTS="):
                        slots.add(os.fsdecode(item.split(b"=", 1)[1]))
                active[name] = os.pidfd_open(int(proc.name))
        except OSError:
            continue
    if len(slots) > 1:
        raise RuntimeError("Searches use different CPU slot directories")
    return active, next(iter(slots), None)


def search(name, existing=None):
    if existing is not None:
        try:
            select.select([existing], [], [])
        finally:
            os.close(existing)
    folder = OUT/name
    arm,metric,seed = JOBS[name]
    if (folder/"params.json").exists() and (folder/"best_algorithm.py").exists():
        return
    cmd = [sys.executable, "-Bu", "-m", "scripts.llamea_mto", "--arm", arm,
           "--metric", metric, "--de-reference", REF, "--representation", "ALL",
           "--cases", *map(str,range(1,9)), "--mode", "full", "--seeds", "42","43",
           "--run-seed", str(seed), "--candidates", "100", "--evaluations", "20000",
           "--request-timeout", "600", "--eval-timeout", "10800", "--output", folder]
    if folder.exists():
        cmd.append("--resume")
    with (OUT/f"{name}.log").open("a") as log:
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)


def report(futures):
    rows = []
    for name,(arm,metric,seed) in JOBS.items():
        folder = OUT/name
        history = []
        for path in folder.glob("exp-*/log.jsonl"):
            with path.open() as file:
                history.extend(json.loads(line) for line in file if line.endswith("\n"))
        valid = [(i,r["metadata"]["mto"]) for i,r in enumerate(history,1) if (r.get("metadata") or {}).get("mto")]
        generation, best = min(valid, key=lambda item:item[1]["fitness"], default=("",{}))
        status = "pending"
        if (folder/"best_algorithm.py").exists():
            status = "complete"
        elif name in futures:
            job = futures[name]
            status = "failed" if job.done() else "running" if job.running() else "pending"
        rows.append(dict(run=name, feedback=metric, arm=arm, seed=seed, status=status,
                         generations=len(history), valid=len(valid), best_generation=generation,
                         pairs=40, FE_per_task=10000, seeds="42 43", HPO=4,
                         AOCC_higher=best.get("aocc",""), DE_gain_pct_higher=best.get("gain","")))
    save("progress.csv",rows,OUT)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--concurrency",type=int,choices=range(1,31),default=30)
    parser.add_argument("--pair-workers",type=int,choices=range(9),default=0,
                        help="Parallel case groups per search (0 keeps parallel HPO)")
    parser.add_argument("--cpu-limit",type=int,default=120)
    parser.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    if args.cpu_limit < 1:
        parser.error("--cpu-limit must be positive")
    os.environ["PFMT_PAIR_WORKERS"] = str(args.pair_workers)
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/".scheduler.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        python = ".venv-benchmark/bin/python"
        if not args.replay:
            if not REF.exists() or json.loads(REF.read_text())["evaluations"] != 20000:
                subprocess.run([python,"-B","-m","scripts.llamea_mto.representation_de"],check=True)
            client = CerebellumLLM(os.getenv("CEREBELLUM_BASE_URL","http://127.0.0.1:18000/v1"))
            if client.model not in client.models():
                raise SystemExit("Cerebellum model unavailable")
            active, shared = active_searches()
            order = sorted(JOBS, key=lambda k:k not in active)
            print(f"Adopting {len(active)} searches, concurrency {args.concurrency}",flush=True)
            print(f"Case workers {args.pair_workers}, shared CPU limit {args.cpu_limit}",flush=True)
            with tempfile.TemporaryDirectory(dir="/tmp") as slots, ThreadPoolExecutor(args.concurrency) as pool:
                os.environ.update(PFMT_SLOTS=shared or slots,PFMT_CPU_LIMIT=str(args.cpu_limit))
                jobs = {k:pool.submit(search,k,active.get(k)) for k in order}
                report(jobs)
                while wait(jobs.values(),timeout=60).not_done:
                    report(jobs)
                report(jobs)
                for job in jobs.values():
                    job.result()
        subprocess.run([python,"-Bu","-m","scripts.llamea_mto.paper_hpo","--joint"],check=True)


if __name__=="__main__":
    main()
