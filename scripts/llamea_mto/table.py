"""Descriptive statistics over seeds, keeping failed candidates visible."""
import csv
from statistics import mean, stdev


def write_table(path, settings, candidates, metric="aocc"):
    label = "mean_AOCC_higher_better" if metric == "aocc" else "mean_ratio_lower_better"
    with path.open("w", newline="") as file:
        table = csv.writer(file)
        table.writerow(["id", "algorithm", "status", "representation", "mode", "cases",
                        "seeds", "FE_per_task", label, "seed_SD"])
        for index, (name, result) in enumerate(candidates, 1):
            records = result["records"] if result else []
            expected = {(case, seed) for case in settings.cases for seed in settings.seeds}
            observed = {(r["case"], r["seed"]) for r in records}
            status = "failed" if not records else "incomplete"
            scores = []
            if observed == expected and len(records) == len(expected):
                status = "ok"
                for seed in settings.seeds:
                    values = [v for r in records if r["seed"] == seed for v in r[metric]]
                    scores.append(mean(values))
            table.writerow([index, name, status, settings.representation,
                            settings.mode, " ".join(map(str, settings.cases)),
                            " ".join(map(str, settings.seeds)), settings.evaluations // 2,
                            mean(scores) if scores else "", stdev(scores) if len(scores) > 1 else ""])


def search_table(path, history, metric):
    with path.open("w", newline="") as file:
        table = csv.writer(file)
        table.writerow(["generation", "algorithm", "status", "feedback", "AOCC", "gain_pct", "loss"])
        for generation, item in enumerate(history, 1):
            result = item.get("mto") or {}
            table.writerow([generation, item["name"], "ok" if result else "failed", metric,
                            result.get("aocc"), result.get("gain"), result.get("fitness")])
