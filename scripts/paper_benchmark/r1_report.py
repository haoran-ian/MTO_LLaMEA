"""Recompute R1 global-clock AOCC and Table II effects on fully matched seeds."""
import csv
import json
from pathlib import Path
import numpy as np
from scripts.llamea_mto.aocc import area, extrema
from .additional import METHODS
from .runner import load_tasks, PAPER_ALGORITHMS

BASE = Path("benchmark_results")
OUT = BASE / "full-r1"
WINNERS = [f"{arm}-{i:02}" for arm in ("aocc", "gain") for i in range(1, 6)]
FAMILY = {**dict.fromkeys(["AT-MFEA", "MFEA-AKT", "MFEA-DGD", "MFMP", "MTEA-AD"], "GA"),
          "BLKT-DE": "DE", "MKTDE": "DE", "MTES-KG": "CMA-ES"}
PAPER = dict(zip(FAMILY, [.78, -6.54, -136.34, -9.80, 1.06, 8.11, -3.82, -26.27]))


def save(name, rows):
    path = OUT / name
    with path.with_suffix(".tmp").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    path.with_suffix(".tmp").replace(path)


def trajectories():
    folders = {(int(p.parts[-4][4:]), p.parts[-3], int(p.parts[-2][4:])): p.parent
               for p in OUT.glob("R1/case*/*/seed*/result.json")}
    seeds = [s for s in range(32) if all((c, m, s) in folders
             for c in range(1, 9) for m in METHODS)]
    if not seeds:
        raise SystemExit("Waiting for the first matched seed, see progress.csv")
    rows = []
    for case in range(1, 9):
        limits = [extrema(t.table) for t in load_tasks(case, "R1")]
        for name in METHODS:
            for seed in seeds:
                folder = folders[case, name, seed]
                with np.load(folder/"trace.npz") as trace:
                    points = trace["improvements"]
                    end = trace["checkpoints"][-1]
                if tuple(end[:3]) != (100000, 50000, 50000) or np.any(np.diff(points[:, 0]) <= 0):
                    raise ValueError(folder)
                for t in (0, 1):
                    history = points[points[:, 1] == t][:, [0, 2]]
                    if history[-1, 1] != end[3+t]:
                        raise ValueError(folder)
                    rows.append(dict(method=name, case=case, seed=seed, task=t, FE=50000,
                                     best=end[3+t], aocc=area(history.tolist(), 100000, limits[t])))
    return seeds, rows


def main():
    seeds, rows = trajectories()
    status = "incomplete"
    if len(seeds) == 32:
        audit = json.loads((OUT/"incumbent_audit.json").read_text())
        if not audit["success"] or audit["checked_incumbents"] != 3072:
            raise ValueError("Incomplete independent audit")
        status = "audited"
    save("raw_results.csv", rows)
    files = [BASE/"aocc-r1/baselines.csv", *(BASE/"paired-r1"/(m+".csv") for m in WINNERS)]
    for path in files:
        with path.open() as file:
            rows.extend(csv.DictReader(file))
    data = {m: np.full((16, 32, 2), np.nan) for m in PAPER_ALGORITHMS+WINNERS}
    for r in rows:
        cell = data[r["method"]][2*(int(r["case"])-1)+int(r["task"]), int(r["seed"])]
        if int(r["FE"]) != 50000 or np.isfinite(cell).any():
            raise ValueError(r)
        cell[:] = float(r["best"]), float(r["aocc"])
    data = {m: v[:, seeds] for m, v in data.items()}
    if not all(np.isfinite(v).all() for v in data.values()):
        raise ValueError("Missing or invalid matched scores")
    count = len(seeds)
    weights = np.random.default_rng(42).multinomial(count, [1/count]*count, 10000).T/count
    # Include the observed means as column zero before paired resampling.
    weights = np.column_stack((np.full(count, 1/count), weights))
    final = {m: x[:, :, 0]@weights for m, x in data.items()}
    summary, paired = [], []
    for scope, start in [("all_1_8", 0), ("unseen_pieces_5_8", 8)]:
        def gain(name, ref):
            return np.median(100*(1-final[name][start:]/final[ref][start:]), axis=0)

        areas = {m: x[start:, :, 1].mean(axis=0)@weights for m, x in data.items()}
        for name, area_mean in areas.items():
            gain_de = gain(name, "DE")
            baseline = FAMILY.get(name)
            row = dict(scope=scope, method=name, new_runs=status, matched_seeds=count,
                       FE_per_task=50000, AOCC_higher=area_mean[0], DE_gain_pct_higher=gain_de[0],
                       family_STO=baseline, transfer_pct_higher="", paper_pct="", diff_pp="")
            metrics = {"AOCC": area_mean, "DE_gain": gain_de}
            if baseline:
                effect = gain(name, baseline)
                row["transfer_pct_higher"] = effect[0]
                metrics["transfer"] = effect
                if start == 0:
                    row.update(paper_pct=PAPER[name], diff_pp=effect[0]-PAPER[name])
            for key in ("AOCC", "DE_gain", "transfer"):
                interval = ("", "")
                if key in metrics and count > 1:
                    interval = np.percentile(metrics[key][1:], [2.5, 97.5])
                row[key+"_low"], row[key+"_high"] = interval
            summary.append(row)
        for name in PAPER_ALGORITHMS:
            diff = areas["aocc-05"]-areas[name]
            direct = gain("aocc-05", name)
            delta = final["aocc-05"][start:, 0]-final[name][start:, 0]
            row = dict(scope=scope, opponent=name, new_runs=status, matched_seeds=count,
                       FE_per_task=50000, wins=int((delta < 0).sum()), ties=int((delta == 0).sum()),
                       losses=int((delta > 0).sum()))
            for label, values in [("AOCC_difference", diff), ("direct_gain_pct", direct)]:
                row[label] = values[0]
                bounds = np.percentile(values[1:], [2.5, 97.5]) if count > 1 else ("", "")
                row[label+"_low"], row[label+"_high"] = bounds
            paired.append(row)
    save("aocc05_vs_paper.csv", paired)
    save("comparison.csv", summary)
    print(status, "matched seeds", seeds, flush=True)


if __name__ == "__main__":
    main()
