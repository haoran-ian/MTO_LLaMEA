"""Rebuild Table II and the representation-rank summaries using verified pairs."""
import csv
import sys
import hashlib
import json
import PFMT
from pathlib import Path
import numpy as np
from scipy.stats import rankdata

from .runner import PAPER_ALGORITHMS as NAMES
from .objective import OFFICIAL

OUT = Path("benchmark_results/paper")
REPS = ["R1", "R2", "R3", "R4", "R5"]
# landscape_MTO.pdf, p.6. Order follows the eight multitasking columns.
FAMILY = {**dict.fromkeys(["AT-MFEA", "MFEA-AKT", "MFEA-DGD", "MFMP", "MTEA-AD"], "GA"),
          "BLKT-DE": "DE", "MKTDE": "DE", "MTES-KG": "CMA-ES"}
PAPER = [[.78, -6.54, -136.34, -9.80, 1.06, 8.11, -3.82, -26.27],
         [7.01, -26.35, -106.73, -12.35, 7.26, 11.56, 2.74, -106.03],
         [5.62, -15.02, -98.69, -56.29, 9.26, 27.27, 13.70, -43.83],
         [3.50, -13.11, -101.10, -6.34, 4.82, 5.15, .89, -20.93],
         [.23, -7.64, -116.24, -11.27, 1.71, 5.69, -9.33, -6.06]]


def save(name, rows):
    path = OUT/name
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="") as file:
        table = csv.DictWriter(file, fieldnames=rows[0])
        table.writeheader()
        table.writerows(rows)
    temp.replace(path)


def verify_inputs():
    ref = json.loads(Path(__file__).with_name("SOURCE_MAP.json").read_text())
    paths = {Path(row["source"]): row["sha256"] for row in ref["implemented"].values()}
    for group in ("models", "benchmark_data"):
        for name, digest in ref[group+"_sha256"].items():
            paths[Path(PFMT.__file__).parent/group/name] = digest
    for path, digest in paths.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Input changed: {path}")
    for rep in REPS:
        for case in range(1, 9):
            files = list((OFFICIAL/rep).glob(f"{rep}_PF_MTSO{case}_*.m"))
            text = files[0].read_text()
            if len(files) != 1 or "Prob.N = 50;" not in text or "Prob.maxFE = 2 * 50 * 1000;" not in text:
                raise ValueError(files)
    return len(paths)


def read():
    data = np.full((5, 11, 16, 32), np.nan)
    with (OUT/"raw_results.csv").open() as file:
        for r in csv.DictReader(file):
            key = (REPS.index(r["rep"]), NAMES.index(r["method"]),
                   2*(int(r["case"])-1)+int(r["task"]), int(r["seed"]))
            if (np.isfinite(data[key]) or int(r["FE"]) != 50000 or
                    not 0 <= float(r["audit_error"]) <= 1e-9 or not np.isfinite(float(r["best"]))):
                raise ValueError(r)
            data[key] = float(r["best"])
    return data


def effects(rep, values, paper, weights):
    for (method, base), target in zip(FAMILY.items(), paper):
        x, y = values[[NAMES.index(method), NAMES.index(base)]]
        matched = np.isfinite(x+y).all(axis=0)
        row = dict(rep=rep, method=method, STO=base, FE_per_task=50000,
                   matched_seeds=int(matched.sum()), paper_pct=target, status="incomplete",
                   observed_pct="", diff_pp="", low_pct="", high_pct="", same_sign="",
                   paper_in_interval="", median_pair_mean_pct="", median_pair_sum_pct="",
                   min_task_pct="", max_task_pct="", negative_tasks="")
        if matched.all():
            a, b = x.mean(axis=1), y.mean(axis=1)
            if np.any(b <= 0):
                raise ValueError((rep, base))
            gains = 100*(1-a/b)
            estimate = np.median(gains)
            samples = np.median(100*(1-(x@weights)/(y@weights)), axis=0)
            low, high = np.percentile(samples, [2.5, 97.5])
            pair_gain = 100*(1-a.reshape(8, 2).sum(1)/b.reshape(8, 2).sum(1))
            row.update(status="audited", observed_pct=estimate, diff_pp=estimate-target,
                       low_pct=low, high_pct=high, same_sign=target*estimate > 0,
                       paper_in_interval=low <= target <= high,
                       median_pair_mean_pct=np.median(gains.reshape(8, 2).mean(1)),
                       median_pair_sum_pct=np.median(pair_gain),
                       min_task_pct=gains.min(), max_task_pct=gains.max(), negative_tasks=int((gains < 0).sum()))
        yield row


def overview(rows):
    lines = ["# PFMT 表 II 复核", "",
             "每组 100000 FE，每任务 50000 FE，32 个种子。各格为论文值 → 本地值，单位 %，越大越好。",
             "星号表示论文点估计落在本地种子重采样 95% 区间外。该区间不能用来证明两种实现等价。", "",
             "| 算法 | 参照 | R1 | R2 | R3 | R4 | R5 |", "|---|---|---:|---:|---:|---:|---:|"]
    for method, ref in FAMILY.items():
        cells = [method, ref]
        for r in rows:
            if r["method"] == method:
                value = "未完成"
                if r["status"] == "audited":
                    value = f"{r['observed_pct']:+.2f}" + ("" if r["paper_in_interval"] else "＊")
                cells.append(f"{r['paper_pct']:+.2f} → {value}")
        lines.append("| " + " | ".join(cells) + " |")
    valid = [r for r in rows if r["status"] == "audited"]
    if len(valid) == 40:
        errors = [abs(r["diff_pp"]) for r in valid]
        largest = max(valid, key=lambda r: abs(r["diff_pp"]))
        lines.extend(["", "## 核验结论", "",
                      f"40 项中 {sum(r['same_sign'] for r in valid)} 项方向一致，绝对偏差中位数为 {np.median(errors):.2f} 个百分点。"
                      f"其中 {sum(d < 1 for d in errors)} 项绝对偏差小于 1 个百分点。",
                      f"最大偏差为 {largest['rep']} 的 {largest['method']}，相差 {abs(largest['diff_pp']):.2f} 个百分点。"
                      f"本地 16 个任务的改善率范围为 {largest['min_task_pct']:.2f}% 至 {largest['max_task_pct']:.2f}%。",
                      "", "### 改善方向不同的结果", ""])
        for r in valid:
            if not r["same_sign"]:
                lines.append(f"- {r['rep']} {r['method']} 的本地 95% 区间为 [{r['low_pct']:.2f}%, {r['high_pct']:.2f}%]。"
                             f"按组内改善率均值汇总为 {r['median_pair_mean_pct']:.2f}%，按组内目标和汇总为 {r['median_pair_sum_pct']:.2f}%。")
    lines.extend(["", "主口径取 16 个任务实例的改善率中位数。论文称 8 个任务，未说明组内聚合顺序。",
                  "原文正文写每任务 100000 FE。这里依据 40 个官方类设置每组共 100000 FE。",
                  "图 5 出现第 6 名，正文只列 5 种编码，故 ranks.csv 仅报告 5 种编码的本地排名。"])
    (OUT/"comparison.md").write_text("\n".join(lines)+"\n")


def main():
    inputs = verify_inputs()
    data = read()
    weights = np.random.default_rng(42).multinomial(32, [1/32]*32, 10000).T/32
    rows = [r for rep, v, p in zip(REPS, data, PAPER) for r in effects(rep, v, p, weights)]
    save("table_II.csv", rows)
    overview(rows)
    stats, ranks = [], []
    for m, method in enumerate(NAMES):
        x = data[:, m]
        complete = np.isfinite(x).all()
        if complete:
            rank = rankdata(x, axis=0, method="average")
        for i, rep in enumerate(REPS):
            for t, scores in enumerate(x[i]):
                n = np.isfinite(scores).sum()
                stats.append(dict(rep=rep, method=method, case=t//2+1, task=t%2,
                                  FE=50000, seeds=n, status="audited" if n == 32 else "incomplete",
                                  mean_best_lower=scores.mean() if n == 32 else "",
                                  SD=scores.std(ddof=1) if n == 32 else ""))
            q = np.percentile(rank[i], [25, 50, 75]) if complete else ("", "", "")
            ranks.append(dict(method=method, rep=rep, FE=50000, status="audited" if complete else "incomplete",
                              rank_lower_Q1=q[0], median=q[1], Q3=q[2]))
    save("task_statistics.csv", stats)
    save("ranks.csv", ranks)
    checks = []
    for source in ("aocc-r1/baselines.csv", "full-r1/raw_results.csv"):
        path = OUT.parent/source
        if not path.exists():
            continue
        with path.open() as file:
            for r in csv.DictReader(file):
                value = data[0, NAMES.index(r["method"]), 2*(int(r["case"])-1)+int(r["task"]), int(r["seed"])]
                if np.isfinite(value):
                    checks.append(abs(value-float(r["best"])))
    valid = [r for r in rows if r["status"] == "audited"]
    summary = dict(verified_input_hashes=inputs, verified_problem_budgets=40,
                   verified_scores=int(np.isfinite(data).sum()), expected_scores=data.size,
                   effects=len(valid), expected_effects=40, same_sign=sum(int(r["same_sign"]) for r in valid),
                   paper_in_interval=sum(int(r["paper_in_interval"]) for r in valid),
                   R1_rechecked=len(checks), R1_disagreements=sum(int(x > 1e-9) for x in checks),
                   R1_max_error=max(checks, default=None))
    (OUT/"validation.json").write_text(json.dumps(summary, indent=2))
    print(summary, flush=True)
    if summary["R1_disagreements"]:
        raise ValueError("R1 checkpoint mismatch")
    if len(valid) == 40:
        from .figures import main as plot
        plot()
    elif "--partial" not in sys.argv:
        raise SystemExit("Incomplete, see progress.csv")


if __name__ == "__main__":
    main()
