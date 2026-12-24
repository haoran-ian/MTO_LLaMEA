"""Export raw per-task results and clearly labelled partial aggregate tables."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from .runner import atomic_json


def write_csv(path,rows):
    if not rows:return
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory',type=Path);a=p.parse_args()
    root=a.directory.resolve();rows=[];groups=defaultdict(list)
    for path in sorted(root.glob('R*/case*/*/seed*/result.json')):
        r=json.loads(path.read_text())
        if r['status']!='complete':continue
        for t,(value,fe) in enumerate(zip(r['best'],r['evaluations'])):
            row=dict(representation=r['representation'],case=r['case'],algorithm=r['algorithm'],seed=r['seed'],task=t,best=value,evaluations=fe,total_evaluations=r['total_evaluations'],elapsed_seconds=r['elapsed_seconds'])
            rows.append(row);groups[(r['representation'],r['case'],r['algorithm'],t)].append(value)
    write_csv(root/'raw_results.csv',rows)
    statistics=[];means={}
    for (rep,case,alg,t),values in sorted(groups.items()):
        means[(rep,case,alg,t)]=float(np.mean(values))
        statistics.append(dict(representation=rep,case=case,algorithm=alg,task=t,runs=len(values),mean=float(np.mean(values)),median=float(np.median(values)),std=float(np.std(values,ddof=1)) if len(values)>1 else 0.0,minimum=min(values),maximum=max(values),complete_32_runs=len(values)==32))
    write_csv(root/'statistics.csv',statistics)
    families={'BLKT-DE':'DE','MKTDE':'DE','AT-MFEA':'GA','MFEA-AKT':'GA','MFEA-DGD':'GA','MFMP':'GA','MTEA-AD':'GA','MTES-KG':'CMA-ES'}
    effects=[];agg=defaultdict(list)
    for (rep,case,alg,t),value in sorted(means.items()):
        base=families.get(alg)
        if base is None or (rep,case,base,t) not in means:continue
        sto=means[(rep,case,base,t)]
        if sto==0:continue
        delta=100*(sto-value)/sto
        nruns=len(groups[(rep,case,alg,t)]);nbase=len(groups[(rep,case,base,t)])
        effects.append(dict(representation=rep,case=case,algorithm=alg,task=t,baseline=base,sto_mean=sto,mto_mean=value,transfer_effect_percent=delta,mto_runs=nruns,sto_runs=nbase,complete_32_runs=nruns==nbase==32))
        agg[(rep,alg)].append(delta)
    write_csv(root/'transfer_effects.csv',effects)
    aggregate=[dict(representation=rep,algorithm=alg,available_task_instances=len(v),median_task_effect_percent=float(np.median(v)),scope='Exploratory if fewer than 32 runs per algorithm/task; paper table aggregation over 8 pairs needs confirmation.') for (rep,alg),v in sorted(agg.items())]
    atomic_json(root/'summary.json',dict(completed_runs=len(rows)//2,task_results=len(rows),statistics=statistics,transfer_effect_aggregates=aggregate))
    print(json.dumps(dict(completed_runs=len(rows)//2,raw_results=str(root/'raw_results.csv'),aggregates=aggregate),indent=2))


if __name__=='__main__':main()
