"""Compare complete matched seeds at 50000 FE/task with Table II."""
import csv
import json
import os
from pathlib import Path
import numpy as np

base = Path("benchmark_results")
root = base / "de-100k"
old = base / "python-r1-first-four"
paper = json.loads(Path(__file__).with_name("SOURCE_MAP.json").read_text())
methods = ["DE", "BLKT-DE", "MKTDE"]
weights = np.random.default_rng(42).multinomial(32, [1/32]*32, size=10000)/32


def load(rep):
    scores = np.full((3, 16, 32), np.nan)
    paths = []
    folder = root / rep
    manifest = folder / "manifest.json"
    reuse = rep == "R1" and (old / "incumbent_audit.json").exists()
    if manifest.exists() and "DE" in json.loads(manifest.read_text())["config"]["algorithms"]:
        reuse = False
    if reuse:
        check = json.loads((old / "incumbent_audit.json").read_text())
        if not check["success"] or check["checked_incumbents"] != 2048:
            raise ValueError("Invalid archive audit")
        if not (old / "R1_50000.csv").exists():
            from . import compare
        paths.append(old / "R1_50000.csv")
    if (folder / "incumbent_audit.json").exists():
        audit = json.loads((folder / "incumbent_audit.json").read_text())
        if audit["success"]:
            paths.append(folder / "raw_results.csv")
    for path in paths:
        with path.open() as file:
            for row in csv.DictReader(file):
                if int(row["evaluations"]) != 50000 or row.get("representation", rep) != rep:
                    raise ValueError(f"Budget or representation mismatch in {path}")
                task = 2*(int(row["case"])-1) + int(row["task"])
                scores[methods.index(row["algorithm"]), task, int(row["seed"])] = float(row["best"])
    return scores, reuse


def effect(de, mto):
    return np.median(100*(1 - mto/de), axis=0)


def rows():
    for rep in ("R1", "R2", "R3", "R4", "R5"):
        scores, reuse = load(rep)
        for i, key in enumerate(("BLKT_DE", "MKTDE"), 1):
            target = paper[f"paper_table_II_{key}_percent"][rep]
            data = scores[[0,i]]
            n = int(np.isfinite(data).all(axis=(0,1)).sum())
            row = [rep, methods[i], 50000, n, target]
            if n < 32:
                yield row + ["", "", "", "", "incomplete"]
                continue
            estimate = effect(*data.mean(axis=-1))
            low, high = np.percentile(effect(*(data @ weights.T)), [2.5, 97.5])
            source = "checkpoint" if reuse else "audited"
            yield row + [estimate, estimate-target, low, high, source]


if __name__ == "__main__":
    root.mkdir(exist_ok=True)
    path = root / "table_II.csv"
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    with tmp.open("w", newline="") as file:
        table = csv.writer(file)
        table.writerow(["rep","method","FE_per_task","matched_seeds","paper_pct","observed_pct",
                        "difference_pp","low_pct","high_pct","status"])
        table.writerows(rows())
    tmp.replace(path)
    print(path.read_text())
