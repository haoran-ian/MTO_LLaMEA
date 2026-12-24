"""Exploratory comparison at 60 attempts and at the current search frontier."""
import csv
import json
from itertools import islice
from pathlib import Path
from statistics import median

from .compare import save

ROOT = Path("runs/joint")


def main():
    with (ROOT/"progress.csv").open() as f:
        runs = list(csv.DictReader(f))
    rows = []
    for run in runs:
        folder = ROOT/run["run"]
        with next(folder.glob("exp-*/log.jsonl")).open() as f:
            history = [json.loads(line) for line in islice(f, int(run["generations"]))]
        assert len(history) >= 60
        for stage, limit in [("equal", 60), ("latest", len(history))]:
            valid = [(i, r["metadata"]["mto"]) for i,r in enumerate(history[:limit],1)
                     if (r.get("metadata") or {}).get("mto")]
            i, best = min(valid, key=lambda pair: pair[1]["fitness"])
            rows.append(dict(stage=stage, run=run["run"], seed=run["seed"], attempts=limit,
                             valid=len(valid), winner=i, pairs=40, FE_per_task=10000,
                             AOCC_higher=best["aocc"], DE_gain_pct_higher=best["gain"],
                             transfer=best["params"].get("transfer","")))
    save("interim.csv",rows,ROOT)
    for group in sorted({r["run"][:-3] for r in rows}):
        sample = [r for r in rows if r["stage"]=="equal" and r["run"][:-3]==group]
        gains = [r["DE_gain_pct_higher"] for r in sample]
        print(group, round(median(r["AOCC_higher"] for r in sample),4),
              round(median(gains),2), sum(x>0 for x in gains), [round(x,1) for x in gains])


if __name__ == "__main__":
    main()
