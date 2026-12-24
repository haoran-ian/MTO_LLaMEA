"""Independent official-evaluator audit of archived best vectors, outside FE budgets."""
import argparse
import json
from pathlib import Path
import numpy as np
from .objective import official_module
from .runner import load_tasks,atomic_json


def official_values(result,folder):
    rep=result['representation'];mod=official_module(rep)
    tasks=load_tasks(result['case'],rep)
    with np.load(folder/'trace.npz',allow_pickle=False) as trace:
        for i,task in enumerate(tasks):
            x=trace[f'best_x_{i}'].astype(np.float32)
            original=mod.FingeringTask.__new__(mod.FingeringTask)
            original.musicSheet=task.task.musicSheet;original.dim=task.task.dim
            original.Rdim=task.task.Rdim;original.nNotes=task.nnotes
            original.rules=mod.defaultRules;original.use_penalty=False
            if rep=='R1':keys=original.decode(x)
            elif rep=='R2':keys=mod.topk_truncation_mapping(task.nnotes,x)[0]
            elif rep=='R3':keys=mod.sequential_selection_wo_replace(task.nnotes,x)[0]
            else:keys=mod.decoder_latent(task.nnotes,x,task.task._load_model())[0]
            value=original.fingering_difficulty(keys) if rep=='R1' else original.fingering_difficulty(keys,task.nnotes)[0]
            yield float(value)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory',type=Path);a=p.parse_args()
    root=a.directory.resolve();checks=[]
    for path in sorted(root.glob('R*/case*/*/seed*/result.json')):
        result=json.loads(path.read_text())
        if result['status']!='complete':continue
        for i,value in enumerate(official_values(result,path.parent)):
            error=abs(value-result['best'][i])
            checks.append(dict(result=str(path.relative_to(root)),task=i,official_value=value,recorded_value=result['best'][i],absolute_error=error,success=error<=1e-9))
    success=bool(checks) and all(x['success'] for x in checks)
    atomic_json(root/'incumbent_audit.json',dict(success=success,kind='Official Python evaluator; additional offline checks outside optimization budgets',checked_incumbents=len(checks),checks=checks))
    print(json.dumps(dict(success=success,checked_incumbents=len(checks),max_error=max((x['absolute_error'] for x in checks),default=None))),flush=True)
    if not success:raise SystemExit(2)


if __name__=='__main__':main()
