"""Exact local-rule lookup acceleration, derived from the official evaluator.

No approximate surrogate: every table entry executes the official rule body.
The original score is a sum of local transitions, with a preceding-finger term
only for three monophonic events. Decode in float32, as the MATLAB wrappers do.
"""
import ast
import hashlib
import importlib.util
import itertools
from pathlib import Path
import sys

import numpy as np
from PFMT.FTask import FTask
from PFMT import utils

ROOT = Path(__file__).resolve().parents[1]
OFFICIAL = ROOT / 'third_party' / 'pfmt-representation' / 'representation'
OFFSETS = np.array([0, 0, 5, 15, 25, 30])
COUNTS = np.array([0, 5, 10, 10, 5, 1])
MODULES = {}


def official_module(rep):
    if rep in MODULES:
        return MODULES[rep]
    path = OFFICIAL / rep / 'Tasks'
    names = ('utils', 'decoder_operator', 'vae', 'FingeringTask')
    saved = {n: sys.modules.get(n) for n in names}
    for n in names:
        sys.modules.pop(n, None)
    sys.path.insert(0, str(path))
    try:
        spec = importlib.util.spec_from_file_location('FingeringTask', path / 'FingeringTask.py')
        mod = importlib.util.module_from_spec(spec)
        sys.modules['FingeringTask'] = mod
        spec.loader.exec_module(mod)
    finally:
        sys.path.pop(0)
        for n in names:
            if saved[n] is None:
                sys.modules.pop(n, None)
            else:
                sys.modules[n] = saved[n]
    MODULES[rep] = mod
    return mod


def transition_function():
    source = OFFICIAL / 'R1' / 'Tasks' / 'FingeringTask.py'
    tree = ast.parse(source.read_text())
    rule = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'defaultRules')
    loop = next(n for n in rule.body if isinstance(n, ast.For))
    # Remove look-ahead/slice extraction and the final loop bookkeeping only.
    args = 'prev_note curr_note next_note peek_note prev_finger curr_finger action_finger hand isFirst'.split()
    fn = ast.FunctionDef(name='transition', args=ast.arguments(posonlyargs=[], args=[ast.arg(arg=n) for n in args], kwonlyargs=[], kw_defaults=[], defaults=[]), body=loop.body[3:-2] + [ast.Return(value=ast.UnaryOp(op=ast.USub(), operand=ast.Name(id='reward', ctx=ast.Load())))], decorator_list=[])
    mod = ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[]))
    scope = {'FingeringTask': official_module('R1').FingeringTask, 'itertools': itertools, 'np': np}
    exec(compile(mod, str(source), 'exec'), scope)
    return scope['transition']


def ordered_options(notes, hand):
    out = []
    for local in range(COUNTS[len(notes)]):
        finger = list(utils.key2finger[int(OFFSETS[len(notes)] + local)])
        if hand == '1':
            finger.reverse()
        if notes != sorted(notes):
            order = np.argsort(notes)
            if hand == '1':
                order = order[::-1]
            finger = np.array(finger)[np.argsort(order)].tolist()
        out.append(finger)
    return out


class RuleTable:
    def __init__(self, task, cache_dir):
        self.task = task
        self.nnotes = task.nNotes
        source = (OFFICIAL / 'R1' / 'Tasks' / 'FingeringTask.py').read_bytes()
        sheet = task.musicSheet
        signature = hashlib.sha256(source + repr((sheet.RHand, sheet.LHand)).encode() + b'local-rule-table-v1').hexdigest()
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        path = cache_dir / f'{signature}.npz'
        if path.exists():
            with np.load(path, allow_pickle=False) as data:
                self.cost, self.prev, self.curr, self.nxt, self.triple, self.hands = [data[k] for k in ('cost', 'prev', 'curr', 'nxt', 'triple', 'hands')]
        else:
            fn = transition_function()
            costs, prev, curr, nxt, triple, hands = [], [], [], [], [], []
            offset = 0
            for hand, notes in enumerate((sheet.RHand, sheet.LHand)):
                opts = [ordered_options(event, str(hand)) for event in notes]
                for j in range(len(notes) - 1):
                    dependent = j > 0 and all(len(notes[k]) == 1 for k in (j-1, j, j+1))
                    tab = np.zeros((5, 10, 10))
                    for p in range(len(opts[j-1]) if dependent else 1):
                        for c, cf in enumerate(opts[j]):
                            for a, af in enumerate(opts[j+1]):
                                tab[p,c,a] = fn(notes[j-1] if j else [-1], notes[j], notes[j+1], notes[j+2] if j+2 < len(notes) else [-1], opts[j-1][p] if j else [-1], cf, af, str(hand), j == 0)
                    costs.append(tab)
                    prev.append(offset + max(0, j-1)); curr.append(offset+j); nxt.append(offset+j+1)
                    triple.append(dependent); hands.append(hand)
                offset += len(notes)
            self.cost = np.array(costs)
            self.prev, self.curr, self.nxt = map(np.array, (prev, curr, nxt))
            self.triple, self.hands = np.array(triple), np.array(hands)
            import os, tempfile
            with tempfile.NamedTemporaryFile(dir=cache_dir, suffix='.npz', delete=False) as f:
                temp = Path(f.name)
            np.savez_compressed(temp, cost=self.cost, prev=self.prev, curr=self.curr, nxt=self.nxt, triple=self.triple, hands=self.hands)
            os.replace(temp, path)
        self.index = np.arange(len(self.curr))
        self.nr, self.nl = sheet.dim

    def __call__(self, keys):
        local = np.asarray(keys, dtype=int) - OFFSETS[self.nnotes]
        p = np.where(self.triple, local[:,self.prev], 0)
        values = self.cost[self.index, p, local[:,self.curr], local[:,self.nxt]]
        return values[:,self.hands == 0].sum(axis=1)/self.nr + values[:,self.hands == 1].sum(axis=1)/self.nl


class Task:
    def __init__(self, task, cache_dir):
        self.task = task
        self.dim = task.get_dim()
        self.rep = task.representation
        self.table = RuleTable(task, cache_dir)
        self.nnotes = task.nNotes
        self.mask_to_key = np.full(32, -1, dtype=int)
        for k, finger in utils.key2finger.items():
            self.mask_to_key[sum(1 << int(f) for f in finger)] = int(k)
        self.calls = 0
        self.best = np.inf
        self.best_x = None

    def decode(self, x):
        x = np.asarray(x[:, :self.dim], dtype=np.float32)
        b, d = x.shape[0], len(self.nnotes)
        if self.rep == 'R1':
            # Original thresholds use <= at each upper bin boundary.
            keys = np.empty((b,d), dtype=int)
            for k in range(1,6):
                pick = self.nnotes == k
                thresholds = np.arange(1, COUNTS[k], dtype=np.float64) / COUNTS[k]
                keys[:,pick] = np.searchsorted(thresholds.astype(np.float32), x[:,pick], side='left') + OFFSETS[k]
            return keys
        if self.rep == 'R2':
            ranks = np.argsort(x.reshape(b,d,5), axis=2)
            mask = np.zeros((b,d), dtype=int)
            for k in range(1,6):
                pick = self.nnotes == k
                mask[:,pick] = (1 << ranks[:,pick,-k:]).sum(axis=2)
            return self.mask_to_key[mask]
        if self.rep == 'R3':
            # Preserve the OFFICIAL implementation's event-index multiplier i.
            keys = np.empty((b,d), dtype=int)
            offsets = np.r_[0,np.cumsum(self.nnotes)]
            for k in range(1,6):
                events = np.flatnonzero(self.nnotes == k)
                z = x[:,offsets[events,None] + np.arange(k)]
                available = np.broadcast_to(np.arange(5), (b,len(events),5)).copy()
                mask = np.zeros((b,len(events)),dtype=int)
                for j in range(k):
                    pos = np.clip(np.floor(z[:,:,j] * events),0,4-j).astype(int)
                    selected = np.take_along_axis(available,pos[:,:,None],axis=2)[:,:,0]
                    mask |= 1 << selected
                    keep = np.arange(4-j)[None,None,:] + (np.arange(4-j)[None,None,:] >= pos[:,:,None])
                    available = np.take_along_axis(available,np.broadcast_to(keep,(b,len(events),4-j)),axis=2)
                keys[:,events] = self.mask_to_key[mask]
            return keys
        import torch
        model = self.task._load_model()
        with torch.no_grad():
            z = torch.as_tensor(x.reshape(-1,model.latent_size),dtype=torch.float32)
            decoded = model.sample(z=6*z-3).numpy().reshape(b,d,5)
        ranks = np.argsort(decoded,axis=2)
        mask = np.zeros((b,d),dtype=int)
        for k in range(1,6):
            pick = self.nnotes == k
            mask[:,pick] = (1 << ranks[:,pick,-k:]).sum(axis=2)
        return self.mask_to_key[mask]

    def evaluate(self, x):
        x = np.clip(np.asarray(x),0,1)
        values = self.table(self.decode(x))
        j = int(np.argmin(values))
        if values[j] < self.best:
            self.best, self.best_x = float(values[j]), x[j,:self.dim].copy()
        self.calls += len(x)
        return values


def tasks_for_case(case, rep, cache_dir):
    group = FTask(case=case, representation=rep, mode='full')
    return [Task(t, cache_dir) for t in group.tasks]
