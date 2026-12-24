"""Compare accelerated evaluation against official decoders and rule functions."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import time

import numpy as np
from PFMT.benchmarks import benchmark_cases
from .objective import ROOT, OFFICIAL, official_module, tasks_for_case
from .runner import atomic_json, source_manifest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--samples',type=int,default=8)
    a=p.parse_args()
    rng=np.random.default_rng(20261221)
    checks=[]
    start=time.monotonic()
    for rep in ('R1','R2','R3','R4','R5'):
        mod=official_module(rep)
        seen=set()
        for case in range(1,9):
            tasks=tasks_for_case(case,rep,ROOT/'benchmark_results'/'cache')
            source=next((OFFICIAL/rep).glob(f'{rep}_PF_MTSO{case}_*.m'))
            text=source.read_text()
            raw=re.search(r'Prob.D\s*=\s*\[([^]]+)\]',text).group(1)
            if not re.fullmatch(r'[\d\s,+*.-]+',raw):raise ValueError('Unexpected MATLAB dimension expression')
            expected=[int(eval(x,{'__builtins__':{}})) for x in raw.split(',')]
            if expected!=[t.dim for t in tasks]:raise ValueError(f'{rep} case{case} dimensions mismatch')
            for piece,t in zip(benchmark_cases[case],tasks):
                if piece in seen:continue
                seen.add(piece)
                original=mod.FingeringTask.__new__(mod.FingeringTask)
                original.musicSheet=t.task.musicSheet
                original.dim=t.task.dim;original.Rdim=t.task.Rdim
                original.nNotes=t.nnotes;original.rules=mod.defaultRules
                original.use_penalty=False
                x=rng.random((a.samples,t.dim)).astype(np.float32)
                boundary=np.array([0,.1,.2,.3,.4,.5,.6,.7,.8,.9,1],dtype=np.float32)
                x=np.concatenate((x,np.broadcast_to(boundary[:,None],(len(boundary),t.dim))))
                keys=t.decode(x)
                values=t.table(keys)
                errors=[];key_equal=True;pfmt_errors=[]
                for row,k,y in zip(x,keys,values):
                    if rep=='R1':ref=original.decode(row)
                    elif rep=='R2':ref=mod.topk_truncation_mapping(t.nnotes,row)[0]
                    elif rep=='R3':ref=mod.sequential_selection_wo_replace(t.nnotes,row)[0]
                    else:ref=mod.decoder_latent(t.nnotes,row,t.task._load_model())[0]
                    key_equal &= bool(np.array_equal(k,ref))
                    original_y=original.fingering_difficulty(ref) if rep=='R1' else original.fingering_difficulty(ref,t.nnotes)[0]
                    errors.append(abs(float(y)-float(original_y)))
                    pfmt_errors.append(abs(float(y)-float(t.task.evaluate(row)[0])))
                item=dict(representation=rep,piece=piece,dimension=t.dim,candidates=len(x),decoded_keys_identical=key_equal,max_official_objective_error=max(errors),max_pfmt_objective_error=max(pfmt_errors))
                checks.append(item)
                print(json.dumps(item),flush=True)
                if not key_equal or max(errors)>1e-9 or max(pfmt_errors)>1e-9:
                    raise ValueError(f'Evaluation equivalence failed: {item}')
    report=dict(success=True,elapsed_seconds=time.monotonic()-start,sources=source_manifest(),checks=checks,
                data_source='Existing PFMT wheel NPZ caches; original PIG TXT not present. Dimensions verified against all 40 official MATLAB problems.',
                implementation_notes=['R3 event-index multiplier preserved from published code.','Original per-hand mean sum preserved.','Float32 decode matches official MATLAB wrapper.','ELA/GP and LLaMEA are not part of this benchmark run.'])
    a.output.parent.mkdir(parents=True,exist_ok=True)
    atomic_json(a.output,report)
    print(json.dumps({'success':True,'checks':len(checks),'elapsed_seconds':report['elapsed_seconds']}),flush=True)


if __name__=='__main__':main()
