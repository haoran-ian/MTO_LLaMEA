"""Recompute paired version effects and the frozen winner's ranks on PFMT."""
from concurrent.futures import ProcessPoolExecutor

from .historical import OUT, REPS, VARIANTS
from . import figures, paper_report as paper
from scripts.llamea_mto import frozen_report as frozen, frozen_plot
import numpy as np

ORIGINAL = {alias: name for name, alias in VARIANTS.items()}
CHANGED = [paper.NAMES.index(name) for name in VARIANTS]


def historical(current):
    old = current.copy()
    old[:, CHANGED] = np.nan
    for r in frozen.read(OUT/"verified.csv"):
        r["method"] = ORIGINAL[r["method"]]
        key = frozen.index(r)
        if not np.isnan(old[key]) or int(r["FE"]) != 50000 or not 0 <= float(r["audit_error"]) <= 1e-9:
            raise ValueError(r)
        old[key] = float(r["best"])
    if not np.isfinite(old).all():
        raise ValueError("Incomplete version comparison, see progress.csv")
    return old


def bootstrap(n):
    return np.random.default_rng(42).multinomial(n, [1/n]*n, 10000).T/n


def factorial(current, old):
    m, c = map(paper.NAMES.index, ("MTES-KG", "CMA-ES"))
    for start in (0, 4):
        weights = bootstrap(32-start)
        for rep, x, y, ref in zip(REPS, current, old, paper.PAPER):
            target = ref[-1]
            row = dict(rep=rep, first_seed=start, seeds=32-start, FE_per_task=50000, paper_pct=target)
            for init, a in (("single", x[m]), ("mean", y[m])):
                for rule, b in (("penalty", x[c]), ("projection", y[c])):
                    u, v = a[:, start:], b[:, start:]
                    key = f"{init}_{rule}"
                    row[key+"_pct"] = np.median(100*(1-u.mean(1)/v.mean(1)))
                    if key in ("single_penalty", "mean_projection"):
                        samples = np.median(100*(1-(u@weights)/(v@weights)), axis=0)
                        row[key+"_low"], row[key+"_high"] = np.percentile(samples,[2.5,97.5])
            row["abs_error_reduction_pp"] = abs(row["single_penalty_pct"]-target)-abs(row["mean_projection_pct"]-target)
            yield row


def ranks(current, old):
    data = frozen.load_scores(cached=True)
    scores = data[:, :-1, :, :, 0]
    np.testing.assert_allclose(scores, current, atol=1e-9, rtol=0)
    data[:, CHANGED] = np.nan
    jobs = [(OUT, rep, c, alias) for rep in REPS for c in range(1,9) for alias in ORIGINAL]
    with ProcessPoolExecutor(6) as pool:
        for rows in pool.map(frozen.trajectory, jobs):
            for r in rows:
                r["method"] = ORIGINAL[r["method"]]
                cell = data[frozen.index(r)]
                if not np.isnan(cell).all():
                    raise ValueError(r)
                cell[:] = r["best"], r["aocc"]
    np.testing.assert_allclose(scores, old, atol=1e-9, rtol=0)
    if not np.isfinite(data).all():
        raise ValueError("Incomplete AOCC trajectories")
    return frozen.summarize(data)


def main():
    paper.verify_inputs()
    current = paper.read()
    old = historical(current)
    weights = bootstrap(32)
    rows = [r for rep, x, ref in zip(REPS, old, paper.PAPER) for r in paper.effects(rep,x,ref,weights)]
    controls = {(r["method"],r["rep"]):r for r in frozen.read(OUT.parent/"table_II.csv")}
    for r in rows:
        control = controls[r["method"],r["rep"]]
        r["current_pct"] = float(control["observed_pct"])
        r["abs_error_reduction_pp"] = abs(float(control["diff_pp"])) - abs(r["diff_pp"])
    summary = ranks(current, old)
    paper.save("es_check/factorial.csv", list(factorial(current, old)))
    paper.save("es_check/table_II.csv", rows)
    paper.save("es_check/comparison.csv", summary)
    figures.main(OUT, controls)
    frozen_plot.plot(summary, OUT, "d436dec8")


if __name__ == "__main__":
    main()
