PFMT paper benchmark: Python source ports
=======================================

Scope and status
----------------
This is a Python reimplementation, not a claim of bitwise MATLAB reproduction.
The complete_r1 entry point runs AT-MFEA, MFEA-AKT, MFEA-DGD, MFMP,
MTEA-AD and MTES-KG. It combines these with the five archived baselines
and the ten frozen LLaMEA results. See README.md for inputs and analysis.
The standalone legacy runner keeps the original five-method source hashes.

Official evaluator repository: anandaphan/pfmt-representation, commit
5c0d875 (full revision is in SOURCE_MAP.json).
Algorithm reference: intLyc/MTO-Platform, commit
df73a9d8569740ef92a6d15e3c79fd33f6ba3644 (2026-07-24).
The paper does not pin MToP: this is the last upstream snapshot before the
PFMT repository's last code changes on 2026-07-29. It is an explicit assumption.
Original algorithm sources remain unmodified under scripts/third_party.
Cite the PFMT paper, MToP and individual algorithm papers for research use.

Protocol
--------
* Full-length original task pairs, not the later 50-dimensional window proposal.
* Population 50 per task; 50000 evaluations per task (100000 per pair).
* Seeds 0..31; NumPy PCG64. These are independent reproducible seeds, not MATLAB
  rand/randn stream matches; original paper seeds were not published.
* All five representations supported by the evaluator. First campaign is R1.
* Original code uses the SUM of the two per-hand mean rule costs. Preserve this
  code-level definition despite the different-looking global mean in paper Eq.4.
* Decode float32 as in official MATLAB wrappers. Original R3 event-index
  multiplier is preserved, rather than silently replacing it with a new decoder.
* Official problem constructors default to 100000 TOTAL FE, whereas the paper
  says 100000 PER TASK. The main experiment uses the constructor budget.
* Fixed populations and batchwise evaluation, exact total budget. MKTDE uses F=0.5, CR=0.6,
  shifted source vectors, sequential elitist selection and one charged elite
  evaluation per task per full generation. After 50 initial calls and 979
  rounds of 51 calls, only 21 trials per task fit in the remaining budget.
  This truncates the final generation to avoid an overshoot.
* Best observed objectives and their vectors are archived; accepted-population
  scores and best-ever values are kept distinct. Extra incumbent checks are
  explicitly outside optimization and never fed back to the optimizer.
* Final objective is the paper comparison metric. Improvement FE traces are
  retained for later AOCC analysis; no new AOCC formula is silently substituted.

Data and exact acceleration
---------------------------
The existing PFMT wheel supplies ten NPZ score caches and original VAE weights.
No original PIG TXT files are present. All 40 task-pair dimensions are checked
against the official MATLAB definitions. Matching dimensions is not independent
proof of the raw PIG version; retain the data hashes in SOURCE_MAP.json.

The scoring rule is a sum of local transitions. objective.py extracts the
original rule-loop body via Python AST and evaluates every allowed local
fingering to build exact lookup tables (not an approximate learned surrogate).
Only the preceding monophonic finger can make a three-event dependency.
This preserves original note ordering, chord order, left-hand reversal and
per-hand normalization. Cache keys include score content and original rule code.
verify.py compares against official decoders and rule functions across all five
representations, ten pieces, random points and all interval boundary values.
Do not launch a campaign until evaluator_equivalence.json reports success.

Python port differences
-----------------------
* Random streams and random draw ordering differ from MATLAB.
* BLKT-DE uses sklearn k-means++, one initialization and 100 iterations, matching
  the broad MATLAB defaults. Initialization, convergence and empty-cluster
  handling may differ; therefore no trajectory-equivalence claim is made.
* CMA-ES follows MToP's covariance/path equations, sigma0=0.3, population 50,
  clipped objective evaluation and squared-boundary-violation ranking. NumPy
  symmetric eigendecomposition differs numerically from MATLAB eig.
* GA uses SBX muC=2 and polynomial mutation muM=5. DE uses F=0.5, CR=0.9.
  BLKT-DE uses F=0.5, CR=0.7 with block clustering and elitist selection.
* MATLAB execution is not required. Functional tests are Python tests, not
  evidence of exact agreement with a licensed MATLAB reference run.

Run from /data/hyin/MTO_LLaMEA
------------------------------

    .venv-benchmark/bin/python -m scripts.paper_benchmark

Runs DE, BLKT-DE and MKTDE over R1 through R5. Each completed representation
is summarized and audited before updating the comparison table. When present,
the audited R1 campaign provides the intermediate DE and BLKT-DE scores.
The separate campaign module retains the original 100000 FE/task R1 control.

Interpretation
--------------
The paper Table II publishes aggregate transfer effects, not original per-seed
raw results. summarize.py exports raw values and mean/median/std by task, with
explicit incomplete-run flags. Median transfer effects computed over 16 task
instances should not automatically be identified with the paper's wording
"across 8 tasks" (eight pairs); its exact aggregation order needs confirmation.
No claim of reproducing the paper's numbers is warranted until these settings,
port limitations and aggregate outcomes have been checked.
