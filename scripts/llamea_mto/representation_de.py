"""Generate the two search-seed controls with the Table II DE rule."""
from concurrent.futures import ProcessPoolExecutor
from scripts.paper_benchmark.historical import strict_selection, de, atomic_json, REPS, PAPER
from scripts.paper_benchmark.runner import Context, load_tasks
from .compare import save
import numpy as np

OUT = PAPER.parent/"representation-search"
STRICT = strict_selection(de,"value <= y[t][:k]")


def solve(job):
    rep,case,seed = job
    ctx = Context(load_tasks(case,rep),20000)
    STRICT(ctx,np.random.default_rng(seed),50)
    rows = []
    for i,t in enumerate(ctx.tasks):
        official = t.task.evaluate(t.best_x.astype(np.float32))[0]
        if t.calls != 10000 or abs(official-t.best)>1e-9 or not t.best>0:
            raise ValueError(job)
        rows.append(dict(rep=rep,case=case,seed=seed,task=i,FE=t.calls,best=t.best,
                         audit_error=abs(official-t.best)))
    return rows


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    jobs = [(rep,c,s) for rep in REPS for c in range(1,9) for s in (42,43)]
    with ProcessPoolExecutor(12) as pool:
        rows = [r for pair in pool.map(solve,jobs) for r in pair]
    save("de.csv",rows,OUT)
    best = {rep:{} for rep in REPS}
    for r in rows:
        best[r["rep"]].setdefault(f"{r['case']}:{r['seed']}",[]).append(r["best"])
    atomic_json(OUT/"de-ALL.json",dict(cases=list(range(1,9)),seeds=[42,43],
                representation="ALL", mode="full",evaluations=20000,version="d436dec8",best=best))


if __name__=="__main__":
    main()
