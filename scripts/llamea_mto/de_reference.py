"""Generate the shared R1 training reference with the pinned DE port."""
import json
import sys
from pathlib import Path
import numpy as np
from scripts.paper_benchmark.algorithms import de
from scripts.paper_benchmark.runner import Context, load_tasks

config = dict(cases=[1,2], seeds=[42,43], representation="R1", mode="full", evaluations=2000)
best = {}
for case in config["cases"]:
    for seed in config["seeds"]:
        ctx = Context(load_tasks(case,"R1"),config["evaluations"])
        de(ctx,np.random.default_rng(seed),50)
        assert [t.calls for t in ctx.tasks] == [1000,1000]
        best[f"{case}:{seed}"] = [t.best for t in ctx.tasks]
Path(sys.argv[1]).write_text(json.dumps(dict(**config,best=best),indent=2))
