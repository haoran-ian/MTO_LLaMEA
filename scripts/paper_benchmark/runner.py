"""Resumable, bounded-worker benchmark jobs with raw objectives and FE traces."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import time
import traceback

import numpy as np
from .algorithms import ALGORITHMS as ORIGINAL
from .mktde import mktde

ALGORITHMS = {**ORIGINAL, "MKTDE": mktde}
from .objective import ROOT, tasks_for_case

PAPER_ALGORITHMS = ['GA','AT-MFEA','MFEA-AKT','MFEA-DGD','MFMP','MTEA-AD','DE','BLKT-DE','MKTDE','CMA-ES','MTES-KG']


def atomic_json(path, value):
    path = Path(path)
    temp = path.with_name(path.name+f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps(value,indent=2,allow_nan=False))
    os.replace(temp,path)


@lru_cache(maxsize=8)
def load_tasks(case,rep):
    return tasks_for_case(case,rep,ROOT/'benchmark_results'/'cache')


class Context:
    def __init__(self,tasks,budget):
        self.tasks,self.budget = tasks,budget
        self.dims = [t.dim for t in tasks]
        self.fe = 0
        self.trace = []
        self.records = []
        for task in tasks:
            task.calls,task.best,task.best_x = 0,np.inf,None

    @property
    def remaining(self):
        return self.budget-self.fe

    def evaluate(self,t,x):
        x = np.asarray(x)[:self.remaining]
        if len(x)==0:
            return np.empty(0)
        if x.ndim!=2 or x.shape[1]<self.dims[t] or not np.isfinite(x).all():
            raise ValueError('Invalid generated population')
        old = self.tasks[t].best
        y = self.tasks[t].evaluate(x)
        best = old
        for k,value in enumerate(y,1):
            if value<best:
                self.trace.append((self.fe+k,t,float(value)))
                best = value
        self.fe += len(y)
        self.records.append([self.fe]+[task.calls for task in self.tasks]+[task.best for task in self.tasks])
        return y


def source_manifest():
    def gitrev(name):
        return subprocess.check_output(['git','-C',str(ROOT/'third_party'/name),'rev-parse','HEAD'],text=True).strip()
    hashes = {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'paper_benchmark'/'objective.py',ROOT/'paper_benchmark'/'algorithms.py')}
    return {'official_commit':gitrev('pfmt-representation'),'mtop_commit':gitrev('MTO-Platform'),'port_hashes':hashes,
            'versions':{n:importlib.metadata.version(n) for n in ('PFMT','numpy','scipy','scikit-learn','torch','music21')}}


def run_job(job):
    case,rep,algorithm,seed,budget,population,output,signature = job
    path = Path(output)/rep/f'case{case}'/algorithm/f'seed{seed:03d}'
    path.mkdir(parents=True,exist_ok=True)
    result_path = path/'result.json'
    if result_path.exists():
        previous = json.loads(result_path.read_text())
        if previous.get('signature')==signature and previous.get('status')=='complete':
            return {'case':case,'representation':rep,'algorithm':algorithm,'seed':seed,'status':'cached'}
    started = time.monotonic()
    meta = dict(case=case,representation=rep,algorithm=algorithm,seed=seed,total_budget=budget,population_per_task=population,signature=signature)
    try:
        tasks = load_tasks(case,rep)
        ctx = Context(tasks,budget)
        rng = np.random.default_rng(seed)
        ALGORITHMS[algorithm](ctx,rng,population)
        if ctx.fe!=budget or any(t.calls != budget//2 for t in tasks):
            raise ValueError('Incomplete budget or unevaluated task')
        # Re-evaluate only outside the measured optimization budget, explicitly
        # as a correctness audit (never fed back to the optimizer).
        for task in tasks:
            check = float(task.table(task.decode(task.best_x[None,:]))[0])
            if not np.isclose(check,task.best,atol=1e-10,rtol=1e-12):
                raise ValueError('Incumbent vector/value mismatch')
        np.savez_compressed(path/'trace.npz',improvements=np.asarray(ctx.trace),checkpoints=np.asarray(ctx.records),**{f'best_x_{i}':t.best_x for i,t in enumerate(tasks)})
        meta.update(status='complete',best=[t.best for t in tasks],evaluations=[t.calls for t in tasks],dimensions=ctx.dims,total_evaluations=ctx.fe,elapsed_seconds=time.monotonic()-started)
        atomic_json(result_path,meta)
    except Exception:
        meta.update(status='failed',error=traceback.format_exc(),elapsed_seconds=time.monotonic()-started)
        atomic_json(path/'error.json',meta)
    return meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cases',type=int,nargs='+',choices=range(1,9),default=list(range(1,9)))
    p.add_argument('--representations',nargs='+',choices=['R1','R2','R3','R4','R5'],default=['R1'])
    p.add_argument('--algorithms',nargs='+',choices=list(ALGORITHMS),default=list(ORIGINAL))
    p.add_argument('--seeds',type=int,nargs='+',default=list(range(32)))
    p.add_argument('--evaluations-per-task',type=int,default=100000)
    p.add_argument('--population',type=int,default=50)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--output',type=Path,required=True)
    a = p.parse_args()
    if a.population<4 or a.population%2 or a.evaluations_per_task<a.population or a.evaluations_per_task%a.population:
        p.error('Population must be even >=4; per-task FE must be a positive multiple of population.')
    if not 1<=a.workers<=8:
        p.error('Use 1-8 workers to bound shared-machine resources.')
    for key in ('cases','representations','algorithms','seeds'):
        if len(set(getattr(a,key)))!=len(getattr(a,key)):
            p.error(f'Duplicate {key}')
    output = a.output.resolve()
    output.mkdir(parents=True,exist_ok=True)
    config = vars(a).copy();config['output']=str(output)
    signature_input = {'config':{k:v for k,v in config.items() if k not in ('workers','output')},'sources':source_manifest()}
    if 'MKTDE' in a.algorithms:
        for name in ('mktde.py', 'runner.py'):
            path = Path('paper_benchmark') / name
            signature_input['sources']['port_hashes'][str(path)] = hashlib.sha256((ROOT/path).read_bytes()).hexdigest()
    signature = hashlib.sha256(json.dumps(signature_input,sort_keys=True).encode()).hexdigest()
    manifest_path = output/'manifest.json'
    if manifest_path.exists() and json.loads(manifest_path.read_text())['signature']!=signature:
        p.error('Existing output has a different configuration/source hash; choose a new output directory.')
    atomic_json(manifest_path,dict(signature=signature,**signature_input,started_utc=datetime.now(timezone.utc).isoformat(),kind='Python source-port reproduction; not MATLAB bitwise replication',pending_paper_algorithms=[x for x in PAPER_ALGORITHMS if x not in ALGORITHMS]))
    jobs = [(case,rep,alg,seed,2*a.evaluations_per_task,a.population,str(output),signature) for rep in a.representations for seed in a.seeds for case in a.cases for alg in a.algorithms]
    completed,failed,cached=0,0,0
    def record(r):
        nonlocal completed,failed,cached
        if r['status']=='complete':completed+=1
        elif r['status']=='cached':cached+=1
        else:failed+=1
        atomic_json(output/'progress.json',dict(total=len(jobs),completed=completed,cached=cached,failed=failed,last=r,updated_utc=datetime.now(timezone.utc).isoformat()))
        print(json.dumps({k:v for k,v in r.items() if k not in ('signature','error')},allow_nan=False),flush=True)
    if a.workers==1:
        for job in jobs:record(run_job(job))
    else:
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            futures = {pool.submit(run_job,job):job for job in jobs}
            for f in as_completed(futures):
                try:record(f.result())
                except Exception as exc:
                    job = futures[f]
                    record(dict(case=job[0],representation=job[1],algorithm=job[2],seed=job[3],status='failed',error=repr(exc)))
    print(json.dumps(dict(total=len(jobs),completed=completed,cached=cached,failed=failed)),flush=True)
    if failed:raise SystemExit(2)


if __name__=='__main__':main()
