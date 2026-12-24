"""Run the first R1 campaign, then summarize and independently audit results."""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from .objective import ROOT
from .runner import atomic_json,source_manifest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=ROOT/'benchmark_results/python-r1-first-four')
    a=p.parse_args();output=a.output.resolve();output.mkdir(parents=True,exist_ok=True)
    report = ROOT/'benchmark_results/evaluator_equivalence.json'
    if not report.exists():
        subprocess.run([sys.executable, '-m', f'{__package__}.verify', '--output', report], check=True)
    verification=json.loads(report.read_text())
    if not verification['success'] or verification['sources']!=source_manifest():
        raise SystemExit('Run current-source evaluator verification before the campaign.')
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
    snapshot = ROOT / 'snapshots' / output.name
    if not (output / 'source_snapshot').exists():
        snapshot.mkdir(parents=True, exist_ok=False)
        for path in (ROOT / 'paper_benchmark').glob('*'):
            if path.suffix in ('.py', '.json', '.rst'):
                shutil.copy2(path, snapshot / path.name)
        (output / 'source_snapshot').symlink_to(os.path.relpath(snapshot, output))
    state=dict(pid=os.getpid(),status='running',started_utc=datetime.now(timezone.utc).isoformat(),scope='R1, 8 cases, four algorithms, 32 seeds, 100000 FE/task, 2 workers',steps=[])
    atomic_json(output/'campaign_status.json',state)
    steps=[['runner','--representations','R1','--workers','2','--output',str(output)],['summarize',str(output)],['audit',str(output)]]
    for step in steps:
        state['active_step']=step[0];atomic_json(output/'campaign_status.json',state)
        command=[sys.executable,'-m',f'{__package__}.{step[0]}']+step[1:]
        code=subprocess.call(command,cwd=ROOT.parent,env=env)
        state['steps'].append(dict(step=step[0],returncode=code));atomic_json(output/'campaign_status.json',state)
    if output == (ROOT/'benchmark_results/python-r1-first-four').resolve() and all(s['returncode']==0 for s in state['steps']):
        subprocess.run([sys.executable, '-m', f'{__package__}.compare'], cwd=ROOT.parent, env=env, check=True)
    state.update(status='complete' if all(s['returncode']==0 for s in state['steps']) else 'partial_or_failed',finished_utc=datetime.now(timezone.utc).isoformat(),active_step=None)
    atomic_json(output/'campaign_status.json',state)
    if state['status']!='complete':raise SystemExit(2)


if __name__=='__main__':main()
