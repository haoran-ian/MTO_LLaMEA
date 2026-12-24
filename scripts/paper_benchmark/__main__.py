"""Reproduce the DE family at 100000 evaluations per pair, one representation at a time."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

from .runner import ROOT, atomic_json, source_manifest


def run(module, *args):
    subprocess.run([sys.executable, "-B", "-m", __package__ + "." + module, *args], check=True)


def main():
    os.chdir(ROOT.parent)
    base = Path("benchmark_results")
    out = base / "de-100k"
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / ".lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    state = {"pid": os.getpid(), "status": "running", "audited": []}
    status = out / "status.json"
    atomic_json(status, state)
    try:
        verify = base / "evaluator_equivalence.json"
        report = json.loads(verify.read_text()) if verify.exists() else {}
        sources = source_manifest()
        if not report.get("success") or report["sources"] != sources:
            run("verify", "--output", verify)
        old = base / "python-r1-first-four"
        previous = out / "R1/manifest.json"
        reuse = (old / "incumbent_audit.json").exists()
        if previous.exists():
            reuse = "DE" not in json.loads(previous.read_text())["config"]["algorithms"]
        if reuse and json.loads((old / "manifest.json").read_text())["sources"] != sources:
            raise ValueError("Archived R1 evaluator or algorithm differs")
        run("de_table")
        for rep in ("R1", "R2", "R3", "R4", "R5"):
            directory = out / rep
            methods = ["DE", "BLKT-DE", "MKTDE"]
            if rep == "R1" and reuse:
                methods = ["MKTDE"]
            state["current"] = rep
            atomic_json(status, state)
            run("runner", "--output", directory, "--representations", rep, "--algorithms",
                *methods, "--evaluations-per-task", "50000", "--population", "50", "--workers", "8")
            run("summarize", directory)
            run("audit", directory)
            state["audited"].append(rep)
            atomic_json(status, state)
            run("de_table")
        state.update(status="complete", current=None)
    except BaseException:
        state["status"] = "interrupted_or_failed"
        raise
    finally:
        atomic_json(status, state)


if __name__ == "__main__":
    main()
