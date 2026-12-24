"""Recompute the saved prompt comparison without contacting the model."""
import json
from pathlib import Path

from .table import write_table
from .evaluator import Settings, references, score_code

generated = Path(__file__).parent / "generated"
run = Path(__file__).resolve().parents[2] / "runs/prompt-mto-v2-final"
settings = Settings(**json.loads((run / "manifest.json").read_text())["settings"])
baseline = references(settings)
codes = {
    "BlockDonorDE": (generated / run.name / "best_algorithm.py").read_text(),
    "MTO_Algorithm": (generated / "cerebellum-smoke-verified/best_algorithm.py").read_text(),
    "IncumbentTransfer": (run / "example_prompt.txt").read_text().split("```python")[1].split("```")[0],
}
results = {name: score_code(code, name, settings, baseline) for name, code in codes.items()}
write_table(run / "replay.csv", settings, results.items(), metric="normalized")
print(json.dumps(results, indent=2))
