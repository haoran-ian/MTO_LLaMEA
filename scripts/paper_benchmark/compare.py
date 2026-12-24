"""R1 Table II sensitivity to aggregation, with fixed cases and resampled seeds."""
import csv
import json
from pathlib import Path

import numpy as np

root = Path("benchmark_results/python-r1-first-four")
paper = json.loads(Path(__file__).with_name("SOURCE_MAP.json").read_text())
target = paper["paper_table_II_BLKT_DE_percent"]["R1"]
audit = json.loads((root / "incumbent_audit.json").read_text())
if not audit["success"] or audit["checked_incumbents"] != 2048:
    raise ValueError("Expected a complete audited R1 campaign")

methods = ["DE", "BLKT-DE"]
budgets = [100000, 50000]
values = np.full((2, 2, 8, 2, 32), np.nan)
for i, method in enumerate(methods):
    for case in range(8):
        for seed in range(32):
            path = root / "R1" / f"case{case+1}" / method / f"seed{seed:03d}"
            with np.load(path / "trace.npz") as trace:
                checkpoints = trace["checkpoints"]
            for j, budget in enumerate(budgets):
                row = checkpoints[np.searchsorted(checkpoints[:, 0], 2 * budget)]
                if tuple(row[:3]) != (2 * budget, budget, budget):
                    raise ValueError(f"Missing balanced checkpoint at {path}")
                values[j, i, case, :, seed] = row[3:]
            if not np.array_equal(values[0, i, case, :, seed], json.loads((path / "result.json").read_text())["best"]):
                raise ValueError(f"Final value mismatch at {path}")
if not np.isfinite(values).all():
    raise ValueError("Missing or invalid task results")


def effects(de, blkt):
    delta = 100 * (1 - blkt / de)
    pooled = 100 * (1 - blkt.sum(axis=1) / de.sum(axis=1))
    return [np.median(delta, axis=(0, 1)), np.median(delta.mean(axis=1), axis=0),
            np.median(pooled, axis=0)]


# Use the same seed resample across algorithms and cases to preserve dependence.
weights = np.random.default_rng(42).multinomial(32, [1 / 32] * 32, size=10000)
with (root / "table_II_R1.csv").open("w", newline="") as file:
    table = csv.writer(file)
    table.writerow(["FE_per_task", "aggregation", "paper_pct", "observed_pct", "difference_pp",
                    "seed_bootstrap_low_pct", "seed_bootstrap_high_pct"])
    labels = ["median_16_tasks", "median_8_pair_mean_effects", "median_8_pair_sum_scores"]
    for budget, data in zip(budgets, values):
        samples = effects(*(data @ weights.T / 32))
        for label, estimate, draws in zip(labels, effects(*data.mean(axis=-1)), samples):
            low, high = np.percentile(draws, [2.5, 97.5])
            table.writerow([budget, label, target, estimate, estimate - target, low, high])

# These algorithms do not use the horizon for adaptation.
with (root / "R1_50000.csv").open("w", newline="") as file:
    table = csv.writer(file)
    table.writerow(["algorithm", "case", "task", "seed", "evaluations", "best"])
    for i, case, task, seed in np.ndindex(values[1].shape):
        table.writerow([methods[i], case+1, task, seed, 50000, values[1,i,case,task,seed]])
