# LLaMEA for multitask piano fingering optimization

**English** · [简体中文](README.zh-CN.md)

This project uses LLaMEA to design optimizers for PFMT. It tests whether sharing information between two piano fingering tasks helps, how the choice of feedback affects the search, and how the generated algorithms compare with 11 published baselines across five representations (R1–R5).

[Setup](#setup) · [Joint search](#joint-search) · [Paper benchmark](#paper-benchmark) · [R1 experiments](#r1-experiments) · [Research slides](docs/MTO_vs_Other_Paradigms_LLaMEA-MTO.pptx) · [Paper](docs/landscape_MTO.pdf)

## Setup

Run commands from the repository root (`/data/hyin/MTO_LLaMEA` on the experiment host). The two environments are already installed there. To rebuild them, keep the wheel in `pfmt/` and the pinned sources in `scripts/third_party/`.

```bash
uv venv --python 3.10 .venv-benchmark
uv pip install --python .venv-benchmark/bin/python -r requirements-benchmark.lock --index-strategy unsafe-best-match
uv venv --python 3.12 .venv-llamea
uv pip install --python .venv-llamea/bin/python -r requirements-llamea.lock
```

Only online generation needs `VLLM_API_KEY` and a running model endpoint. Set the key in your environment. The default endpoint is `http://127.0.0.1:18000/v1`. Override it with `CEREBELLUM_BASE_URL` or open the Cerebellum tunnel in a separate terminal after replacing `USERNAME`.

```bash
ssh -N -T -o ExitOnForwardFailure=yes -J USERNAME@ssh.liacs.nl -L 127.0.0.1:18000:127.0.0.1:8000 USERNAME@cerebellum
```

### Offline smoke test

```bash
.venv-llamea/bin/python -m scripts.llamea_mto --backend offline --candidates 1 --cases 1 2 --mode full --evaluations 40 --seeds 42 43 --eval-timeout 180
```

The [random search example](scripts/llamea_mto/prompts/example.txt) samples each task independently and tracks its best solution. The command uses 20 function evaluations (FE) per task and writes `candidates.csv` in a new directory under `runs/`. Only replay trusted code and checkpoints.

### Repository layout

| Path | Contents |
|---|---|
| [docs](docs/) | Research design and benchmark paper |
| `scripts/llamea_mto/`, `runs/` | Generation, evaluation and search records, including `runs/migration.json` |
| `scripts/llamea_mto/generated/<run>/` | Candidate code, winners and controls |
| `scripts/paper_benchmark/`, `benchmark_results/` | Python baselines, evaluator checks and reports |
| `scripts/snapshots/<run>/` | Source snapshots for individual experiments |
| `scripts/gp_fgenerator/` | GECCO 2026 sampling, ELA and GP reference code. The original is in `/data/hyin/GP_exp/gp_fgenerator` |

`paper_benchmark` and `third_party` at the root are compatibility links. `scripts/benchmark_results` points to the root results directory. Logs link to the corresponding source files. See [AGENTS.md](AGENTS.md) for project conventions.

## Joint search

The current experiment gives each candidate one score across all 40 task pairs (five representations × eight full-length cases). One optimizer instance handles both tasks in each pair. State is separate across representations. The first run builds the DE reference using the PFMT CPU decoder.

```bash
.venv-llamea/bin/python -m scripts.llamea_mto.joint --concurrency 30 --pair-workers 8 --cpu-limit 120
```

The six groups cross three prompt constraints with two feedback metrics. All use the same random search example.

| Prompt | Constraint |
|---|---|
| STO | Search each task independently |
| Free | Let the model decide whether and how to share information |
| MTO | Implement explicit transfer and allow independent search at `transfer=0` |

Qwen3.8-27B uses temperature 0.7, a 4,096-token limit and thinking disabled. Each group has five searches, normally seeded 1001–1005. Each search gets 100 attempts including initialization and failures. ConfigSpace samples four configurations of 1–3 numeric parameters per candidate using the search seed. The first MTO configuration sets `transfer` to zero. Review the code to verify compliance.

- **Search** uses seeds 42 and 43, 10,000 FE per task and 6.4 million FE per fully evaluated candidate. Each configuration runs on all 40 pairs. The limits are 300 seconds per pair and seed and a configured evaluation timeout of 10,800 seconds.
- **Selection** uses the group metric for tuning, feedback and ranking. Feedback includes the joint loss and representation scores. Both metrics are saved. The first configuration wins ties.
- **Evaluation** freezes code and parameters, then uses 50,000 FE per task and seeds 0–31. MTO winners with nonzero transfer also run with transfer disabled. All pieces appeared during search, so this tests new seeds and a larger budget. It cannot establish generalization to unseen pieces.

### Metrics

Higher values are better for both metrics. LLaMEA minimizes the corresponding loss.

- **AOCC** measures performance throughout the search. After each FE on the shared clock, a visited task scores `1 − log1p(best so far − optimum) / log1p(worst − optimum)`. Unvisited tasks score zero. Dynamic programming tracks fingerings at consecutive events for each hand to obtain evaluator-only bounds. Bounds over the full discrete space may be unattainable in some encodings. Average over time, tasks, cases, seeds and representations with equal weights. Improvement timestamps suffice for exact integration. Loss is `1 − AOCC`. This metric is specific to this project.
- **Gain** measures final quality. Average final difficulty over seeds separately for each task and method, then compute `100 × (1 − candidate / DE)` at equal budgets. Take the median across 80 task instances. Positive percentages favor the candidate. Loss is the negative median.

### Monitoring and offline evaluation

| Command | Purpose |
|---|---|
| `.venv-llamea/bin/python -m scripts.llamea_mto.joint` | Default scheduling with 30 searches and four parallel configurations per search |
| `.venv-llamea/bin/python -m scripts.llamea_mto.interim` | Compare the first 60 attempts and the latest available results |
| `.venv-llamea/bin/python -m scripts.llamea_mto.joint --replay` | Evaluate all 30 frozen winners offline |
| `.venv-llamea/bin/python -m unittest scripts.llamea_mto.tests.test_joint` | Check all 40 pairs at 10 FE per task with both search evaluation seeds |

- `runs/joint/progress.csv` updates every minute with attempts, valid candidates, winning generation and scores. Only `complete` indicates a finished search. Each `runs/joint/joint-*/` stores configuration, prompts, API logs, candidate scores, summary, parameters and a winner link.
- `runs/joint/interim.csv` uses the progress snapshot and individual `log.jsonl` files. `equal` includes failures in the first 60 attempts. `latest` uses each search's current count. Each winner follows its original metric. The terminal prints group medians, the number of positive gains and individual gains. This exploratory comparison includes the replacement below.
- `benchmark_results/representation-search/` contains `de.csv` and `de-ALL.json` (d436dec8 strict replacement, population 50, audit tolerance 1e-9) and the implementation check `offline_check.csv`.
- `benchmark_results/joint-paper/` contains pooled results in `joint.csv` and per-representation results in `methods.csv`, `groups.csv`, `paired.csv` and `comparison.png`. The `pairs_5_8` subset contains seen pieces. Check `progress.json` for failed batches.

**Replacement on 2026-12-24.** AOCC-Free-05 stopped after 36 attempts with zero valid candidates under seed 1005. The replacement uses seed 1006 and 100 fresh attempts with the same prompt, tuning and evaluation seeds. Report the 36 failures and interrupted evaluation separately as additional cost. The group mean includes the replacement, which may introduce selection bias. The matched STO comparison uses only the first four searches and leaves the fifth entry blank.

### Parallel evaluation and recovery

With `--pair-workers 0`, four configurations run concurrently. With `--pair-workers 8`, each worker handles one case across all five representations, both seeds and four configurations in sequence. The evaluator restores representation, case and seed order before selecting one configuration. The two tasks stay together to preserve transfer and the AOCC clock. R3 uses the official event indices and float32 inputs to look up equivalent finger permutations.

Case workers share 120 CPU slots through local file locks. Waiting for a slot does not consume evaluation time. The server allows 16 simultaneous model requests. To run fewer searches, use `.venv-llamea/bin/python -m scripts.llamea_mto.joint --concurrency 15 --pair-workers 8`.

Rerun the same command after interruption. The scheduler adopts running searches and checks history IDs, configuration and prompts on recovery. It can recover a logged first generation and reuse a pending response with a matching seed. Partial evaluations restart from scratch. Completed attempts count once. Scheduling changes apply to new or restored workers. Sampling and recovery can change later trajectories.

Offline timing uses the first DE_MTO from joint-gain-free-02 with its four configurations and the same decoder. Outputs go to `benchmark_results/representation-search/`. Check `exact_match=True` before comparing `seconds_lower`. Single-candidate latency depends on CPU load and cannot predict aggregate throughput alone.

| Command | Output and protocol |
|---|---|
| `.venv-benchmark/bin/python -m scripts.llamea_mto.feedback_speed` | `feedback_speed.csv`, 200 FE per task, matched DE, both execution orders, scores and selected records |
| `.venv-benchmark/bin/python -m scripts.llamea_mto.feedback_speed --full` | `feedback_full.csv`, 10,000 FE per task, eight case workers against archived results |
| `.venv-benchmark/bin/python -m scripts.llamea_mto.feedback_speed --control` | `feedback_control.csv`, same budget, four configuration workers against archived results |

## Paper benchmark

The Python reproduction compares the direction and magnitude of within-family gains in Table II and the representation ranks in Figure 5. It uses the pinned PFMT and MToP sources, ten pieces and two pretrained weight files. No MATLAB or model server is required.

```bash
.venv-benchmark/bin/python -m scripts.paper_benchmark.all_reps
```

Each of 11 algorithms runs on eight full-length pairs per representation with population 50 per task and NumPy PCG64 seeds 0–31. **The 40 released problem classes specify 100,000 FE per pair, or 50,000 per task.** Page 5 of the paper states 100,000 per task. We follow the classes and truncate the final generation. Numerical agreement cannot resolve which budget the authors used.

Forty single-threaded processes handle 14,080 jobs and 28,160 task endpoints. Compatible audited `full-r1` and `de-100k` archives can be reused. The evaluator checks returned vectors independently with the original Python scorer and absolute tolerance 1e-9. GA, DE, BLKT-DE and CMA-ES rerun on R1 to check earlier trajectory prefixes. The same command resumes completed work.

### Reading Table II

For each representation, average final difficulty over 32 seeds per task, then take the median of `100 × (1 − MTO / STO)` across 16 task instances. The denominator is GA, DE or CMA-ES according to the family. Higher gains are better. The paper mentions eight tasks without specifying how to combine each pair. Sensitivity analyses take the median over eight pairs after either averaging both gains or summing both difficulties before computing gain.

The 95% percentile intervals use 10,000 paired bootstrap draws of run IDs with seed 42, shared across methods and tasks. Pieces stay fixed. Intervals describe local seed variation. They exclude paper uncertainty, and coverage alone cannot establish equivalence. There is no post hoc tolerance.

| [Results](benchmark_results/paper/) | Interpretation |
|---|---|
| [Progress](benchmark_results/paper/progress.csv) | Audited, failed and expected counts every 15 seconds. Partial means depend on completion order. |
| [Raw scores](benchmark_results/paper/raw_results.csv), [task statistics](benchmark_results/paper/task_statistics.csv) | Task, seed, audit error, mean and sample SD. Lower difficulty is better. |
| [Table II](benchmark_results/paper/table_II.csv), [side-by-side values](benchmark_results/paper/comparison.md) | 40 estimates. `diff_pp` is local minus published in percentage points. `same_sign` checks direction. Stars in the comparison indicate published estimates outside the interval. |
| [Ranks](benchmark_results/paper/ranks.csv) | Median and quartiles of 512 ranks per algorithm across representations, averaging ties. Rank 1 is best. Figure 5 lacks individual values and shows rank 6 for five representations. |
| [Validation](benchmark_results/paper/validation.json) | Inputs, completion, direction and historical R1 differences. `audited` covers budget and score only. |

Use `.venv-benchmark/bin/python -m scripts.paper_benchmark.paper_report --partial` for a snapshot. Incomplete rows omit unmatched estimates. The full command plots all 40 audited entries. Rebuild plots with `.venv-benchmark/bin/python -m scripts.paper_benchmark.figures`.

The [heatmap](benchmark_results/paper/heatmap.png) uses blue for lower and orange for higher local estimates with nonlinear shading. Stars indicate sign reversals. In the [interval plot](benchmark_results/paper/intervals.png), hollow diamonds mark published estimates and blue points and bars show local estimates and intervals. Horizontal scales vary by panel. Both figures are in the [vector PDF](benchmark_results/paper/table_II.pdf).

### Frozen AOCC-05 against 11 baselines

Run `.venv-benchmark/bin/python -m scripts.llamea_mto.frozen` after the full benchmark. This checks whether BlackBoxMTO, selected retrospectively on R1, retains its search efficiency and final quality. It pins the SHA-256 of `scripts/llamea_mto/generated/aocc-05/best_algorithm.py` and uses the full trajectories and `benchmark_results/paired-r1/aocc-05.csv`.

The evaluation uses the paper budget, all five representations and 32 single-threaded processes. Generated code retains NumPy's global RNG and unified dimension. Matched seed IDs do not imply identical PCG64 streams. The evaluator saves final vectors and improvement times, then audits existing vectors on resume. Cases 5–8 contain pieces unseen during R1 generation. R2–R5 share pieces with R1. Selection, test reuse and a single winner limit generalization.

Under `benchmark_results/aocc05/`, `progress.json` records audits and failures, `winner.csv` holds replay scores and `baselines.csv` reconstructs verified endpoints from trajectories. The [table](benchmark_results/aocc05/comparison.csv) and [figure](benchmark_results/aocc05/comparison.pdf) report AOCC, median gain over DE and mean final rank among 12 methods (lower is better). Wins, ties and losses use AOCC-05's perspective. Positive `AOCC_diff` and `direct_gain_pct` favor AOCC-05 against the row method. Paired seed intervals do not correct for selection or multiple comparisons.

Rebuild with `.venv-benchmark/bin/python -m scripts.llamea_mto.frozen_report`. Add `--cached` to reuse verified baselines.

### MToP revision check

The paper does not pin a revision. The primary comparison uses df73a9d8. After both runs above, use `.venv-benchmark/bin/python -m scripts.paper_benchmark.historical` to test whether initialization and boundary handling explain the MTES-KG discrepancy. It reads the benchmark manifest, raw scores, Table II and frozen comparison inputs.

| Method | d436dec8 | df73a9d8 |
|---|---|---|
| MTES-KG | Centroid of 50 uniform samples | One uniform sample |
| CMA-ES | Update with projected vectors | Rank with boundary penalties and update with original vectors |
| DE and MFMP | Strict improvement | Tournament replacement allows ties |

The other seven methods reuse primary results. The same budget and seeds apply, including rechecked pilot seeds 0–3 for both evolution strategies. See `benchmark_results/paper/es_check/progress.csv` and `verified.csv`. In [Table II](benchmark_results/paper/es_check/table_II.csv) and the [intervals](benchmark_results/paper/es_check/intervals.png), positive `abs_error_reduction_pp` favors the older revision. The [factorial analysis](benchmark_results/paper/es_check/factorial.csv) crosses both initialization and boundary rules for all 32 seeds and the 28 nonpilot seeds. The [ranking](benchmark_results/paper/es_check/comparison.png) and [paired results](benchmark_results/paper/es_check/comparison.csv) replace the four affected trajectories.

Rebuild with `.venv-benchmark/bin/python -m scripts.paper_benchmark.historical_report`. Check formulas and budgets with `.venv-benchmark/bin/python -m unittest scripts.paper_benchmark.test_algorithms scripts.paper_benchmark.test_es`. Source data, random streams, vectorization, linear algebra and truncation can all affect agreement with MATLAB.

## R1 experiments

### Commands and inputs

| Experiment | Command | Output |
|---|---|---|
| DE family across R1–R5 | `.venv-benchmark/bin/python -m scripts.paper_benchmark` | [Table II](benchmark_results/de-100k/table_II.csv) |
| Rebuild DE table | `.venv-benchmark/bin/python -m scripts.paper_benchmark.de_table` | Same table with incomplete entries blank |
| Budget sensitivity | `.venv-benchmark/bin/python -m scripts.paper_benchmark.campaign` | [Two budgets](benchmark_results/python-r1-first-four/table_II_R1.csv) |
| Replay early controls | `.venv-llamea/bin/python -m scripts.llamea_mto.replay` | [Replay table](runs/prompt-mto-v2-final/replay.csv) |
| Six online attempts | `.venv-llamea/bin/python -m scripts.llamea_mto --backend cerebellum --candidates 6 --cases 1 2 --mode full --representation R1 --evaluations 2000 --seeds 42 43 --request-timeout 240 --eval-timeout 180` | `runs/cerebellum-*/candidates.csv` |
| Frozen winner against five controls | `.venv-llamea/bin/python -m scripts.llamea_mto.compare` | [Comparison](benchmark_results/aocc-r1/comparison.csv) and [task statistics](benchmark_results/aocc-r1/task_statistics.csv) |

The DE family experiment compares BLKT-DE and MKTDE with DE at the paper benchmark budget. Inspect `benchmark_results/de-100k/status.json` and each representation's `progress.json`, `statistics.csv` and `raw_results.csv`. Only complete matched seeds contribute. The R1 sensitivity analysis checks 512 DE and BLKT-DE trajectories. Their 50,000-FE checkpoints share trajectories with the longer runs and lack separate vector audits. See the [port notes](scripts/paper_benchmark/README-benchmark.rst).

Early replay uses `runs/prompt-mto-v2-final/` and `scripts/llamea_mto/generated/cerebellum-smoke-verified/best_algorithm.py` on R1 cases 1–2, seeds 42–43 and 200 FE per task. The average ratio `(1 + best difficulty) / (1 + random search best difficulty)` should be about 0.948843 for BlockDonorDE, 0.967522 for MTO_Algorithm and 0.987411 for IncumbentTransfer. These scores use a different budget and metric.

The two six-attempt runs in `runs/aocc-r1` and `runs/aocc-r1-scalable` use (1+1) search, cases 1–2, seeds 42–43 and 1,000 FE per task. The second prompt adds scale and computational constraints. `mean_AOCC` is higher for better candidates. `seed_SD` measures variation across seeds. Invalid attempts have no score.

The frozen comparison uses the second winner, audited R1 budget and DE family results, seeds 0–31 and 50,000 FE per task. It checks prefixes of GA, DE, CMA-ES and BLKT-DE and full MKTDE trajectories. Returned vectors are audited outside the budget. The report covers all cases, cases 3–8 and cases 5–8. Cases 3–4 share pieces with training. Only cases 5–8 contain entirely unseen pieces.

### Paired feedback search

Run `.venv-llamea/bin/python -m scripts.llamea_mto.paired` with both environments, R1 inputs and Cerebellum. It creates `runs/paired-r1/de.json`, launches five paired (1+1) searches and evaluates their winners. Existing search directories are skipped. Seeds 1001–1005 determine request seeds as `1000 × search seed + g` starting at zero. Each run has one initialization and 99 subsequent attempts. Failures count. The model settings match joint search.

Both groups use the same example, full R1 cases 1–2, seeds 42–43 and 1,000 FE per task. Only the objective, feedback and selection differ. Gain uses four task instances. `runs/paired-r1/progress.csv` updates approximately every 20 seconds. Run directories contain `candidates.csv`, `manifest.json`, prompts, `api_calls.jsonl`, evolution logs and `best_algorithm.py`.

Use `.venv-llamea/bin/python -m scripts.llamea_mto.paired_test` for offline evaluation of all ten winners with five controls from `benchmark_results/aocc-r1/baselines.csv` or their source trajectories. Each run produces 512 audited rows under `benchmark_results/paired-r1/`. The primary comparison uses cases 5–8. `comparison.csv` reports status, mean AOCC, median DE gain, group means, sample SD and paired `gain_minus_aocc` differences. Gain differences use percentage points. The 32 evaluation seeds estimate each algorithm's performance. Only five search pairs inform differences between feedback strategies.

### Six additional R1 algorithms

Run `.venv-benchmark/bin/python -m scripts.paper_benchmark.complete_r1` after the five controls and ten paired winners are available. This adds AT-MFEA, MFEA-AKT, MFEA-DGD, MFMP, MTEA-AD and MTES-KG. Sixteen workers handle 1,536 jobs under the paper protocol. See `scripts/paper_benchmark/SOURCE_MAP.json` and the run manifest.

Check `benchmark_results/full-r1/progress.csv` and `incumbent_audit.json` for 3,072 audited endpoints within 1e-9. `raw_results.csv` stores new scores. `comparison.csv` covers 11 baselines and ten winners. `aocc05_vs_paper.csv` isolates the post hoc AOCC-05 comparison. Rebuild with `.venv-benchmark/bin/python -m scripts.paper_benchmark.r1_report`. Incomplete results remain provisional.

The port counts transfers, probes and repeated evaluations. Each task stops at its own budget. MFEA-DGD preserves probe overwrites and skips gradient displacement at zero scale. MFEA-AKT retains parental index inheritance. MFMP keeps the previous slot parameters on complete ties. MTEA-AD uses the matrix inversion lemma and preserves underflow ties. MTES-KG retains the first task's residual external sample slot.

### R1 transfer and feedback ablation

Run `.venv-llamea/bin/python -m scripts.llamea_mto.ablation` for search and evaluation or `.venv-llamea/bin/python -m scripts.llamea_mto.ablation --replay` with frozen `best_algorithm.py`, `params.json` and `summary.json`. The scheduler allows 16 searches by default. Use `--concurrency 8` to reduce this. A lock prevents duplicate schedulers.

The six prompt and metric combinations use five paired seeds each, 100 attempts, four configurations and the same model settings as joint search. R1 cases 1–2, evaluation seeds 42–43 and 1,000 FE per task give 32,000 FE per complete candidate. The training reference is df73a9d8 DE with population 50. Evaluation checks 256 DE endpoints from the paper benchmark for cases 5–8.

Under `runs/transfer-hpo/`, `comparison.csv` reports AOCC and DE gain for 30 winners and ten transfer-off controls at 50,000 FE per task and seeds 0–31. An already disabled winner has an identical control. `contrasts.csv` reports means and sample SD of paired differences for Free minus STO, MTO minus Free, MTO minus off and gain minus AOCC. Positive differences favor the first condition. Treat these five-pair contrasts as exploratory. Exclude blocked, pending and failed runs.

Run `.venv-llamea/bin/python -m unittest scripts.llamea_mto.tests.test_hpo` to check parsing, scoring and selection with fixed responses and configuration seed 1001. `runs/transfer-hpo/offline_check.csv` records implementation checks only.

### Frozen HPO winners against the paper baselines

Run `.venv-benchmark/bin/python -m scripts.llamea_mto.paper_hpo` offline with the 30 frozen R1 winners, `benchmark_results/paper/raw_results.csv`, `benchmark_results/paper/es_check/verified.csv` and `benchmark_results/aocc05/winner.csv`. All representations use the paper budget and seeds 0–31 without retuning. Both budget and pieces change from training. Eighty single-threaded workers evaluate batches of four seeds and audit every endpoint within 1e-9.

Two in-memory adaptations prevent a restart after budget exhaustion in `hpo-gain-sto-01` and seed `default_rng` in `hpo-gain-mto-02`. The `unmodified` columns exclude those winners. Only `hpo-gain-mto-03` needs a separate transfer-off run. The nine other MTO configurations already disable transfer.

Rebuild with `.venv-benchmark/bin/python -m scripts.llamea_mto.paper_hpo_report`. Only complete representations enter the report. Check `benchmark_results/hpo-paper/manifest.json`, `progress.json` and `scores.csv` for parameters, code hashes, failures and audits.

| File | Interpretation |
|---|---|
| `methods.csv` | All eight pairs and unseen cases 5–8. `published_pct` and `replica_pct` compare family gains. The report uses d436dec8 controls and provides df73a9d8 DE separately in `DE_current_pct`. |
| `groups.csv` | Mean over five search winners with 95% intervals from 10,000 resamples of search IDs, seed 42. |
| `paired.csv` | Median gains, paired evaluation-seed intervals and task wins, ties and losses against fixed references. |
| `comparison.png`, `comparison.pdf` | Common DE reference across groups. |
| [Baseline gains over DE](benchmark_results/hpo-paper/baselines_vs_DE.csv) | Per-representation median percentage gains and a supplementary ranking by their unweighted mean. |

`matched_search_STO_pct` compares winners with matched feedback and search seed. `same_code_off_pct` compares a winner against itself with transfer disabled. `rank_vs_11` averages one plus the number of strictly better baselines over tasks. Lower ranks are better. Intervals do not adjust for multiple comparisons or retrospective selection.
