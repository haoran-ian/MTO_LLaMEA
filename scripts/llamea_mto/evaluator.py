"""Real PFMT scoring with per-task budgets and subprocess timeouts."""

import ast
import fcntl
import threading
import time
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
import signal
from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

import numpy as np

from PFMT.ioh import get_suite
from .aocc import area, prepare


REPS = ("R1","R2","R3","R4","R5")


class BudgetExceeded(RuntimeError):
    pass


class BudgetedTask:
    """Small public IOH surface without reset/evaluate bypass methods."""

    def __init__(self, problem, quota, clock):
        self.clock = clock
        self.points = []
        self._problem = problem
        self._quota = quota
        self.calls = 0
        self.bounds = problem.bounds
        self.meta_data = problem.meta_data

    @property
    def state(self):
        return self._problem.state

    def __call__(self, x):
        if self.calls >= self._quota:
            raise BudgetExceeded(f"Per-task quota is {self._quota} evaluations")
        value = self._problem(x)
        self.calls += 1
        self.clock[0] += 1
        if not self.points or value < self.points[-1][1]:
            self.points.append((self.clock[0], float(value)))
        return value


@dataclass
class Settings:
    cases: tuple = (1,)
    representation: str = "R1"
    mode: str = "mini"
    evaluations: int = 40
    seeds: tuple = (42,)
    timeout: float = 60

    def __post_init__(self):
        if self.evaluations < 4 or self.evaluations % 2:
            raise ValueError("evaluations must be even and at least 4")


def new_tasks(settings, case):
    return get_suite(case=case, representation=settings.representation,
                     mode=settings.mode, unified=True)


def references(settings):
    records = {}
    for case in settings.cases:
        for seed in settings.seeds:
            tasks = new_tasks(settings, case)
            rng = np.random.default_rng(seed)
            for _ in range(settings.evaluations // len(tasks)):
                # Match the original shared-vector random-search baseline.
                x = rng.random(tasks[0].meta_data.n_variables)
                for task in tasks:
                    task(x)
            records[f"{case}:{seed}"] = [task.state.current_best.y for task in tasks]
    return records


def validate_code(code):
    # A contract check, not a security sandbox for hostile Python code.
    tree = ast.parse(code)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(alias.name != "numpy" for alias in node.names):
                raise ValueError("Only numpy imports are allowed")
        elif isinstance(node, ast.ImportFrom):
            if node.module != "numpy" or node.level:
                raise ValueError("Only numpy imports are allowed")


def score_code(code, name, settings, baseline=None, audit=False, params=None):
    if settings.representation == "ALL":
        parts = [score_code(code, name, replace(settings, representation=rep), baseline, audit, params)
                 for rep in REPS]
        return dict(fitness=float(np.mean([p["fitness"] for p in parts])),
                    records=[r for p in parts for r in p["records"]])
    validate_code(code)
    scope = {"__name__": "generated_algorithm"}
    exec(compile(code, "<generated_algorithm>", "exec"), scope)
    algorithm_class = scope[name]
    scores, records = [], []
    for case in settings.cases:
        problems = new_tasks(settings, case)
        limits = [prepare(p.task) for p in problems] if baseline is None else None
        for seed in settings.seeds:
            for problem in problems:
                problem.reset()
            clock = [0]
            dim = problems[0].meta_data.n_variables
            quota = settings.evaluations // len(problems)
            tasks = [BudgetedTask(problem, quota, clock) for problem in problems]
            np.random.seed(seed)
            algorithm = algorithm_class(budget=settings.evaluations, dim=dim, **(params or {}))
            if __name__ == "__main__" and settings.evaluations == 20000:
                signal.alarm(300)
            try:
                result = algorithm(tasks)
            finally:
                if __name__ == "__main__":
                    signal.alarm(0)
            if any(task.calls != quota for task in tasks):
                raise ValueError(f"Use exactly {quota} evaluations on every task; "
                                 f"observed {[task.calls for task in tasks]}")
            best = np.array([problem.state.current_best.y for problem in problems])
            values, vectors = (np.asarray(part) for part in result)
            if values.shape != best.shape or vectors.shape != (len(tasks), dim):
                raise ValueError("Return (best_values[T], best_vectors[T, dim])")
            if not np.allclose(values, best, rtol=1e-9, atol=1e-9):
                raise ValueError("Returned values do not match IOH's observed incumbents")
            if not np.all(np.isfinite(vectors)) or np.any((vectors < 0) | (vectors > 1)):
                raise ValueError("Returned vectors must be finite and in [0, 1]")
            record = dict(rep=settings.representation, case=case, seed=seed, dimension=dim, best=best.tolist(),
                          evaluations=[task.calls for task in tasks])
            if baseline is None:
                if not all(np.isclose(p.evaluate(x), y, rtol=0, atol=1e-9)
                           for p,x,y in zip(problems,vectors,best)):
                    raise ValueError("Best vector does not attain the reported value")
                if audit:
                    record["audit_errors"] = []
                    for p, x, y in zip(problems, vectors, best):
                        task = p.task
                        vector = np.asarray(x[:task.get_dim()], dtype=np.float32)
                        raw, _ = type(task).evaluate(task, vector)
                        record["audit_errors"].append(abs(float(raw)-float(y)))
                        if not np.isclose(raw, y, rtol=0, atol=1e-9):
                            raise ValueError("Independent PFMT incumbent audit failed")
                areas = [area(t.points, settings.evaluations, bound) for t,bound in zip(tasks,limits)]
                record["aocc"] = areas
                scores.extend(1 - np.array(areas))
            else:  # Frozen historical comparison.
                reference = np.array(baseline[f"{case}:{seed}"])
                normalized = (1 + best) / (1 + reference)
                record.update(reference=reference.tolist(), normalized=normalized.tolist())
                scores.extend(normalized)
            records.append(record)
    return {"fitness": float(np.mean(scores)), "records": records}


def improvement(records, de):
    """Median over task instances after averaging matched runs per task."""
    gains = []
    for rep,case in sorted({(r.get("rep","R1"),r["case"]) for r in records}):
        rows = [r for r in records if r["case"] == case and r.get("rep","R1") == rep]
        refs = de[rep] if rep in de else de
        ref = np.mean([refs[f"{case}:{r['seed']}"] for r in rows], axis=0)
        if np.any(ref <= 0):
            raise ValueError("DE reference must be positive")
        best = np.mean([r["best"] for r in rows], axis=0)
        gains.extend(100 * (1 - best/ref))
    return float(np.median(gains)), [float(x) for x in gains]


def select_trial(trials, metric, de):
    scores = []
    for trial in trials:
        row = dict(params=trial["params"], aocc=1-trial["fitness"])
        if de is not None:
            row["gain"] = improvement(trial["records"], de)[0]
        scores.append(row)
    best = max(range(len(scores)), key=lambda i: scores[i][metric])
    return dict(trials[best], trials=scores)


@contextmanager
def worker_slot():
    """Share local CPU slots across all searches using independent file locks."""
    folder = os.getenv("PFMT_SLOTS")
    if not folder:
        yield
        return
    count = int(os.environ["PFMT_CPU_LIMIT"])
    start = threading.get_native_id()
    while True:
        for i in range(count):
            with open(f"{folder}/{(start+i)%count}", "a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                yield
                return
        time.sleep(2)


def isolated_score(code, name, settings, baseline=None, audit=False, configs=None, metric="aocc", de=None,
                   pair_workers=None):
    if settings.representation == "ALL" and configs and len(configs)>1:
        workers = int(os.getenv("PFMT_PAIR_WORKERS","0")) if pair_workers is None else pair_workers
        if workers == 0:
            def evaluate(params):
                return isolated_score(code, name, settings, baseline, audit, [params], metric, de)
            with ThreadPoolExecutor(len(configs)) as pool:
                return select_trial(list(pool.map(evaluate, configs)), metric, de)

        def evaluate_case(case):
            subset = replace(settings, cases=(case,))
            with worker_slot():
                return run_worker(code,name,subset,baseline,audit,configs,metric,de,raw=True)

        # Keep both interacting objectives in one algorithm call. Select HPO only after merging.
        with ThreadPoolExecutor(min(workers,len(settings.cases))) as pool:
            cases = list(pool.map(evaluate_case, settings.cases))
        trials = []
        for parts in zip(*cases):
            records = [r for p in parts for r in p["records"]]
            records.sort(key=lambda r:r["rep"])
            losses = [np.mean([1-v for r in records if r["rep"]==rep for v in r["aocc"]])
                      for rep in REPS]
            trials.append(dict(params=parts[0]["params"], records=records, fitness=float(np.mean(losses))))
        return select_trial(trials,metric,de)
    return run_worker(code,name,settings,baseline,audit,configs,metric,de)


def run_worker(code,name,settings,baseline,audit,configs,metric,de,raw=False):
    payload = dict(code=code, name=name, settings=vars(settings), baseline=baseline, audit=audit,
                   configs=configs, metric=metric, de=de, raw=raw)
    root = Path(__file__).resolve().parents[2]
    python = root/".venv-benchmark/bin/python" if settings.representation in ("R4","R5","ALL") else sys.executable
    process = subprocess.run(
        [str(python), "-B", "-m", "scripts.llamea_mto.evaluator", "--worker"],
        cwd=root,
        input=json.dumps(payload, default=lambda v: v.item()), text=True, capture_output=True,
        timeout=settings.timeout, check=True,
        env=dict(PATH=os.defpath, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1"),
    )
    outcome = json.loads(process.stdout)
    if "error" in outcome:
        raise RuntimeError(outcome["error"])
    return outcome


class MTOEvaluator:
    def __init__(self, settings, metric="aocc", de=None, arm=None, seed=0):
        self.arm, self.seed = arm, seed
        self.metric, self.de = metric, de
        self.settings = settings
        self.baseline = None

    def __call__(self, solution, explogger=None):
        try:
            configs = None
            if self.arm:
                space = solution.configspace
                if not space:
                    raise ValueError("Missing HPO space")
                space.seed(self.seed)
                configs = [dict(c) for c in space.sample_configuration(4)]
                if self.arm == "mto":
                    alpha = space["transfer"]
                    if (alpha.lower, alpha.upper) != (0., 1.) or not alpha.__class__.__name__.endswith("FloatHyperparameter"):
                        raise ValueError("Expected transfer range (0.0, 1.0)")
                    configs[0]["transfer"] = 0.
            outcome = isolated_score(solution.code, solution.name, self.settings, self.baseline,
                                     configs=configs, metric=self.metric, de=self.de)
            records = outcome["records"]
            outcome["aocc"] = 1 - outcome["fitness"]
            if self.de is not None:
                gain, per_task = improvement(records, self.de)
                outcome["gain"] = gain
            if self.metric == "gain":
                outcome["fitness"] = -gain
                feedback = (f"Loss = negative median improvement = {-gain:.6f}. "
                            f"Task improvements over DE (%) = {per_task}. Higher improvement is better.")
            else:
                feedback = (f"Global-FE loss (1 - mean MTO-AOCC)={outcome['fitness']:.6f}. "
                            f"Task AOCC (higher is better): {[r['aocc'] for r in records]}")
            if self.settings.representation == "ALL":
                breakdown = {}
                for rep in REPS:
                    subset = [r for r in records if r["rep"] == rep]
                    value = (improvement(subset, self.de)[0] if self.metric=="gain" else
                             np.mean([r["aocc"] for r in subset]))
                    breakdown[rep] = round(float(value),6)
                feedback = (f"Loss = {outcome['fitness']:.6f}. Per-representation {self.metric} "
                            f"(higher is better): {breakdown}.")
            if configs:
                feedback += f" Best tested parameters {outcome['params']}."
            solution.add_metadata("mto", outcome)
            solution.set_scores(outcome["fitness"], feedback)
        except Exception as exc:
            solution.set_scores(float("inf"),
                                "MTO evaluation failed. Follow the interface and per-task budgets.",
                                error=exc)
        return solution


if __name__ == "__main__":
    # The parent supplies a complete immutable experiment description over stdin.
    import contextlib
    import io

    payload = json.load(sys.stdin)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            trials = []
            for params in payload["configs"] or [{}]:
                score = score_code(payload["code"], payload["name"], Settings(**payload["settings"]),
                                   payload["baseline"], payload["audit"], params)
                trials.append(dict(score, params=params))
            if payload.get("raw"):
                result = trials
            else:
                result = select_trial(trials, payload["metric"], payload["de"]) if payload["configs"] else trials[0]
    except Exception:
        result = {"error": traceback.format_exc()}
    print(json.dumps(result, allow_nan=False))
