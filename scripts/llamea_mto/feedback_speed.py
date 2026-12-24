"""Measure end-to-end joint feedback latency without calling a model."""
import argparse
import json
from pathlib import Path
from time import perf_counter

from .representation_de import STRICT, OUT, Context, load_tasks
from .compare import save
from .evaluator import REPS, Settings, isolated_score
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fe",type=int,default=200)
    parser.add_argument("--full",action="store_true",help="Verify against archived 10000 FE training result")
    parser.add_argument("--control",action="store_true",help="Full replay with four HPO workers")
    parser.add_argument("--repeats",type=int,default=2)
    args = parser.parse_args()
    if args.fe < 50 or args.fe%50 or args.repeats < 1:
        parser.error("Use a positive multiple of 50 FE and at least one repeat")
    path = next(Path("runs/joint/joint-gain-free-02").glob("exp-*/log.jsonl"))
    with path.open() as file:
        record = json.loads(next(file))
    configs = [t["params"] for t in record["metadata"]["mto"]["trials"]]
    if args.full or args.control:
        args.fe = 10000
    settings = Settings(tuple(range(1,9)),"ALL","full",2*args.fe,(42,43),10800)
    if args.full or args.control:
        de = json.loads((OUT/"de-ALL.json").read_text())["best"]
        start = perf_counter()
        result = isolated_score(record["code"],record["name"],settings,configs=configs,
                                de=de,metric="gain",pair_workers=0 if args.control else 8)
        elapsed = perf_counter()-start
        archived = record["metadata"]["mto"]
        same = all(result[k]==archived[k] for k in ("records","trials","params"))
        row = dict(candidate=record["name"],pairs=40,seeds="42 43",workers=4 if args.control else 8,FE_per_task=10000,
                   total_FE=6400000,seconds_lower=elapsed,exact_match=same,
                   AOCC_higher=1-result["fitness"],DE_gain_pct_higher=max(t["gain"] for t in result["trials"]))
        save("feedback_control.csv" if args.control else "feedback_full.csv",[row],OUT)
        print(row)
        if not same:
            raise ValueError("Archived feedback mismatch")
        return
    de = {rep:{} for rep in REPS}
    for rep in REPS:
        for case in settings.cases:
            for seed in settings.seeds:
                ctx = Context(load_tasks(case,rep),settings.evaluations)
                STRICT(ctx,np.random.default_rng(seed),50)
                assert [t.calls for t in ctx.tasks] == [args.fe]*2
                de[rep][f"{case}:{seed}"] = [t.best for t in ctx.tasks]

    rows, reference = [], None
    for repeat in range(args.repeats):
        for workers in ([0,4,8] if repeat%2==0 else [8,4,0]):
            start = perf_counter()
            result = isolated_score(record["code"],record["name"],settings,configs=configs,
                                    de=de,metric="gain",pair_workers=workers)
            elapsed = perf_counter()-start
            if reference is None:
                reference = result
            same = result==reference
            best = max(result["trials"],key=lambda t:t["gain"])
            row = dict(repeat=repeat+1,unit="config" if workers==0 else "case",
                       workers=workers or 4, pairs=40, seeds="42 43", configs=4,FE_per_task=args.fe,
                       seconds_lower=elapsed,FE_per_second_higher=640*args.fe/elapsed,
                       AOCC_higher=best["aocc"],DE_gain_pct_higher=best["gain"],exact_match=same)
            print(row,flush=True)
            rows.append(row)
            save("feedback_speed.csv",rows,OUT)
            if not same:
                raise ValueError("Parallel feedback mismatch")


if __name__=="__main__":
    main()
