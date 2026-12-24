"""python -m scripts.llamea_mto --backend cerebellum --candidates 2"""

import argparse
from contextlib import chdir
from datetime import datetime
import importlib.metadata
import json
import os
from pathlib import Path
import random
import subprocess
from zoneinfo import ZoneInfo

import numpy as np

from llamea import LLaMEA, Solution

from .table import write_table
from .evaluator import MTOEvaluator, Settings
from .llm import CerebellumLLM, OfflineLLM

ROOT = Path(__file__).resolve().parents[2]
PROMPTS = Path(__file__).parent / "prompts"


def revision(path):
    return subprocess.check_output(
        ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
    ).strip()


def restore(archive, evaluator, llm, seed):
    experiment = LLaMEA.warm_start(archive)
    if experiment is None:
        raise RuntimeError("Cannot load LLaMEA checkpoint")
    log = archive/"log.jsonl"
    rows = list(map(json.loads,log.read_text().splitlines())) if log.exists() else []
    # LLaMEA writes its first checkpoint before it evaluates the first parent.
    if len(rows)==1 and not experiment.run_history:
        parent = Solution()
        parent.__setstate__(rows[0])
        experiment.run_history.append(parent)
        experiment.population = [parent]
        experiment.generation = 1
        experiment.logger.set_attempt(1)
        experiment.update_best()
    if [r["id"] for r in rows] != [p.id for p in experiment.run_history]:
        raise ValueError(f"History and checkpoint differ in {archive}")
    if rows:
        # The warm start logs the restored population again. Skip just that entry.
        logger = experiment.logger
        def skip_restored(population):
            del logger.log_population
        logger.log_population = skip_restored
    llm.set_logger(experiment.logger)
    llm.seed = seed*1000 + len(rows)
    calls = archive.parent/"api_calls.jsonl"
    if calls.exists():
        last = json.loads(calls.read_text().splitlines()[-1])
        message = json.loads((archive/"conversationlog.jsonl").read_text().splitlines()[-1])
        if last["seed"]==llm.seed and last["status"]=="ok" and message["role"]==llm.model:
            llm.pending = message["content"]
    experiment.f, experiment.llm = evaluator, llm
    print(f"Restored {len(rows)} candidates, cached reply: {hasattr(llm,'pending')}",flush=True)
    return experiment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["cerebellum", "offline"], default="cerebellum")
    parser.add_argument("--metric", choices=["aocc","gain"], default="aocc")
    parser.add_argument("--arm", choices=["sto","free","mto"], help="Transfer ablation with HPO")
    parser.add_argument("--de-reference", type=Path)
    parser.add_argument("--run-seed", type=int)
    parser.add_argument("--cases", type=int, nargs="+", choices=range(1, 9), default=[1])
    parser.add_argument("--representation", choices=["R1","R2","R3","R4","R5","ALL"], default="R1")
    parser.add_argument("--mode", default="mini")
    parser.add_argument("--evaluations", type=int, default=40,
                        help="Total task evaluations per case/seed/candidate; even, >=4")
    parser.add_argument("--candidates", type=int, default=2,
                        help="LLaMEA candidate budget, including initialization")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--request-timeout", type=float, default=120)
    parser.add_argument("--eval-timeout", type=float, default=60)
    parser.add_argument("--base-url", default=os.getenv(
        "CEREBELLUM_BASE_URL", "http://127.0.0.1:18000/v1"))
    parser.add_argument("--model", default="qwen3.8-27b")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--check-service", action="store_true")
    args = parser.parse_args()
    if args.candidates < 1:
        parser.error("--candidates must be positive")
    if args.request_timeout <= 0 or args.eval_timeout <= 0:
        parser.error("Timeouts must be positive")
    if len(set(args.cases)) != len(args.cases):
        parser.error("Cases must not repeat")
    if args.check_service:
        print(CerebellumLLM(args.base_url, args.model, args.request_timeout).models())
        return
    if args.backend == "cerebellum" and not os.getenv("VLLM_API_KEY"):
        parser.error("Set VLLM_API_KEY; OPENAI_API_KEY is not used")

    settings = Settings(tuple(args.cases), args.representation, args.mode,
                        args.evaluations, tuple(args.seeds), args.eval_timeout)
    stamp = datetime.now(ZoneInfo("Europe/Amsterdam")).strftime("%Y%m%d-%H%M%S-%f")
    output = (args.output or ROOT / "runs" / f"{args.backend}-{stamp}").resolve()
    de = None
    if args.de_reference:
        ref = json.loads(args.de_reference.read_text())
        if any(ref[k] != getattr(args,k) for k in ("cases","seeds","representation","mode","evaluations")):
            parser.error("DE reference settings differ from the candidate evaluation")
        de = ref["best"]
    if args.metric == "gain" and de is None:
        parser.error("--metric gain requires --de-reference")
    output.mkdir(parents=True, exist_ok=args.resume)
    prompts = {name: (PROMPTS / f"{name}.txt").read_text()
               for name in ("role", "task", "example")}
    objective = (PROMPTS / f"{args.metric}.txt").read_text().strip()
    prompts["task"] = prompts["task"].replace("{objective}", objective)
    if args.representation == "ALL":
        prompts["task"] += ("\nEach call optimizes a pair independently. One algorithm and one parameter "
                            "configuration are scored across R1 through R5. Aggregate over all "
                            "80 representation-task instances (8 pairs per representation). Use only the supplied budget for each pair.\n")
    if args.arm:
        if args.backend != "cerebellum":
            parser.error("--arm requires the Cerebellum backend")
        from .ablation import task_prompt
        prompts["task"] = task_prompt(prompts["task"], args.arm)
    for name, content in prompts.items():
        path = output / f"{name}_prompt.txt"
        if args.resume and path.read_text() != content:
            raise ValueError(f"Changed prompt {name}")
        if not args.resume:
            path.write_text(content)
    seed = args.run_seed if args.run_seed is not None else args.seeds[0]
    evaluator = MTOEvaluator(settings, args.metric, de, args.arm, seed)
    manifest = {
        "arm": args.arm, "hpo_trials": 4 if args.arm else 0,
        "backend": args.backend, "settings": vars(settings),
        "candidate_budget": args.candidates, "model": args.model,
        "base_url": args.base_url, "metric": args.metric, "run_seed": seed, "de": de,
        "llm_settings": {"timeout": args.request_timeout, "max_tokens": 4096,
                         "enable_thinking": False, "max_retries": 0},
        "llamea_branch": "main",
        "llamea_commit": revision(ROOT / "scripts/third_party" / "LLaMEA"),
        "cerebellum_example_commit": revision(ROOT / "scripts/third_party" / "cerebellum_llm"),
        "versions": {name: importlib.metadata.version(name)
                     for name in ("llamea", "PFMT", "ioh", "numpy", "music21")},
    }
    path = output / "manifest.json"
    if args.resume and json.loads(path.read_text()) != json.loads(json.dumps(manifest)):
        raise ValueError("Changed experiment settings")
    if not args.resume:
        path.write_text(json.dumps(manifest, indent=2))
    llm = (OfflineLLM() if args.backend == "offline" else
           CerebellumLLM(args.base_url, args.model, args.request_timeout,
                         output / "api_calls.jsonl", seed=seed*1000 if args.run_seed is not None else None))
    random.seed(seed)
    np.random.seed(seed)
    print(f"Output: {output}", flush=True)
    print(f"Backend={args.backend}; candidates={args.candidates}; "
          f"evaluations={args.evaluations} total per case/seed/candidate", flush=True)
    with chdir(output):
        generated = ROOT / "scripts/llamea_mto/generated" / output.name
        if args.resume:
            archive = next(output.glob("exp-*/llamea_config.pkl"))
            experiment = restore(archive.parent, evaluator, llm, seed)
        else:
            experiment = LLaMEA(
                f=evaluator, llm=llm, n_parents=1, n_offspring=1,
                role_prompt=prompts["role"], task_prompt=prompts["task"],
                example_prompt=prompts["example"], experiment_name="PFMT-MTO",
                minimization=True, budget=args.candidates,
                max_workers=1, parallel_backend="threading",
                eval_timeout=args.request_timeout + args.eval_timeout + 30,
                HPO=bool(args.arm), adaptive_prompt=False, adaptive_mutation=False,
            )
            if args.arm and not experiment.HPO:
                raise RuntimeError("HPO requires ConfigSpace")
            candidates = generated / "candidates"
            candidates.mkdir(parents=True, exist_ok=False)
            log_code = output / experiment.logger.dirname / "code"
            log_code.rmdir()  # Replace the empty directory created by LLaMEA.
            log_code.symlink_to(os.path.relpath(candidates, log_code.parent))
        best = experiment.run()
        history = [{"name": item.name,
                    "fitness": float(item.fitness) if np.isfinite(item.fitness) else None,
                    "error": item.error, "mto": item.get_metadata("mto")}
                   for item in experiment.run_history]
        success = np.isfinite(best.fitness) and len(history) == args.candidates
        summary = {"success": bool(success), "backend": args.backend,
                   "generated_candidates": len(history),
                   "successful_candidates": sum(item["fitness"] is not None for item in history),
                   "best_name": best.name,
                   "best_fitness": float(best.fitness) if np.isfinite(best.fitness) else None,
                   "history": history}
        (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
        if de is not None:
            from .table import search_table
            search_table(output / "candidates.csv", history, args.metric)
        else:
            write_table(output / "candidates.csv", settings,
                        ((item["name"], item["mto"]) for item in history))
        if success:
            winner = generated / "best_algorithm.py"
            winner.write_text(best.code)
            if args.arm:
                (output / "params.json").write_text(json.dumps(best.get_metadata("mto")["params"]))
            (output / winner.name).symlink_to(os.path.relpath(winner, output))
    print(json.dumps({key: value for key, value in summary.items() if key != "history"}, indent=2))
    if not success:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
