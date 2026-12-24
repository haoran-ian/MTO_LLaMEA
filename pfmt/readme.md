# PFMT — Piano Fingering Multitasking

PFMT provides the eight piano fingering multitasking benchmark cases, five
representations, and customized problems using your own scores. It exposes the
existing fingering rules and decoders through `PFMT.FTask`.


## Requirement
```text 
- python=3.10.0
- music21==9.1.0
- numpy==1.26.0
- torch==2.2.2
```

## IOH interface

`PFMT.ioh` is a single-module adapter using IOH's native
`RealSingleObjective` custom-problem interface. Existing PFMT APIs are unchanged.
Each score is a separate real-valued minimization problem on `[0, 1]^D`.

Create an environment with Python 3.10 (the configured environment uses 3.10.22,
a maintenance release of the documented 3.10 series):

```bash
uv venv --python 3.10 .venv
# Linux/Windows CPU installation; on macOS use the default PyPI index instead.
uv pip install --python .venv/bin/python torch==2.2.2 --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/bin/python -r requirements-ioh.txt
uv pip install --python .venv/bin/python ".[ioh]"
```

On Windows use `.venv/Scripts/python.exe`. Without uv, use
`python3.10 -m venv .venv` and `.venv/bin/python -m pip install` in place of
`uv pip install --python .venv/bin/python`.
The reference dependencies are NumPy 1.26.0, music21 9.1.0, PyTorch 2.2.2 and
IOH 0.3.18. IOH 0.4 requires NumPy 2 and is incompatible with this reference
environment. R1–R3 do not require PyTorch; a smaller installation is
`pip install ".[ioh]"`.

```python
import numpy as np
from PFMT.ioh import get_problem, get_suite

f = get_problem(case=1, task_num=0, representation="R2", mode="mini")
x = np.random.default_rng(42).uniform(f.bounds.lb, f.bounds.ub)
y = f(x)                         # float; smaller is better
fingers, _ = f.task.decode(x)
f.task.save(fingers, path="result.txt")
print(f.meta_data.n_variables)
print(f.state.evaluations, f.state.current_best.y)
f.reset()                        # new independent run; resets IOH state

# Also registered in IOH's factory in this process (use its exact dimension).
import ioh
native = ioh.get_problem(f.meta_data.name, dimension=f.meta_data.n_variables)
native(x)

# Both tasks accept the same vector; each call increments its own counter.
tasks = get_suite(case=1, representation="R2", mode="mini", unified=True)
x = np.zeros(tasks[0].meta_data.n_variables)
values = [task(x) for task in tasks]

# Custom scores and all 8 cases (16 task objects).
custom = get_problem(files=["score.musicxml"], representation="R3")
all_tasks = get_suite(case=None, representation="R1", mode="mini")

# For a unified vector, decode its task-specific prefix:
# fingers, _ = tasks[0].task.decode(x[:tasks[0].task.get_dim()])
```

The task index is zero-based. Without `unified=True`, dimensions are the original
task dimensions. With it, each task in a case uses `max(case.D)` and evaluates
only its own prefix. Cases are not combined into one summed objective. Calling
both tasks counts as two evaluations, matching PFMT's original semantics.
For a case list or `case=None`, the returned list is flattened in case/task order;
each case has its own unified dimension.

`rules`, `device`, `model_path`, and other FTask options can be passed through.
Use `name="unique_configuration"` when comparing different custom scores, rules,
or checkpoints so their logs have distinct labels. R1–R5 always decode the
required number of fingers, so their original count penalty is zero; the IOH
scalar is exactly PFMT's difficulty, with no extra penalty or rescaling. Values
outside `[0, 1]`, NaN and infinity raise errors. No known global optimum is
invented; instance 1 denotes the original, untransformed score.

Run the small example to produce standard IOHanalyzer-compatible logs:

```bash
.venv/bin/python ioh_example.py --case 1 --representation R4 --mode mini --generations 100
.venv/bin/python -m unittest discover -s tests -v
```

The example uses a separate IOH `logger.Analyzer` and a fresh
`ioh.logger.trigger.OnImprovement()` per task: IOH 0.3 keeps one active problem
per logger, and its default trigger shares improvement state between loggers.
Interleaved tasks must not share either. Keep Python references to the triggers
until their loggers are closed (IOH 0.3 retains raw pointers). The example calls
`reset()` to finish each run and closes all loggers. Output goes into
`ioh_data/task0/`, `ioh_data/task1/`, etc. (IOH selects a new task-folder suffix
if it already exists). R4/R5 default to CPU and bundled model checkpoints.

For distribution, build a wheel with `python -m build`. The wheel contains the
adapter, ten benchmark score caches and both model checkpoints; it uses package
resources and does not depend on the source directory or absolute local paths.
On another machine, install `pfmt-0.1.0-py3-none-any.whl[ioh,latent]` with pip
(use the actual wheel filename; dependency packages still need to be installed).

Official API reference:
[IOH custom problems](https://iohprofiler.github.io/IOHexperimenter/python/problem.html).

## Evaluate a benchmark case

```python
import numpy as np
import PFMT

problem = PFMT.FTask(case=1, representation="R2")

print(problem.T)  # 2 tasks
print(problem.D)  # [870, 895] decision variables

rng = np.random.default_rng(42)
vec = rng.uniform(size=max(problem.D))

# Task indices are zero-based: 0, 1, ...
fitness_0, penalty_0 = problem.evaluate(vec, task_num=0)
fitness_1, penalty_1 = problem.evaluate(vec, task_num=1)
```

Both fitness and constraint penalty are minimized. All representations, including
R1, return `(fitness, penalty)`. Penalty is `0.0` by default. Set
`use_penalty=True` to apply the existing Lagrangian count penalty. R1–R5 select
exactly the required number of fingers, so their decoded candidates have zero
count penalty.

`problem.evaluate` accepts a unified candidate of length `max(problem.D)` and uses
the prefix needed by the selected task. For an individual task, `decode` and
`evaluate` require its exact decision dimension. All decision variables must be
finite and between 0 and 1. `problem.Lb` and `problem.Ub` provide per-task bounds.
Task indices run from `0` to `problem.T - 1` and match `problem.tasks[i]`.
Omitting `task_num` selects the first task, `task_num=0`.
Individual benchmark cases also retain `case.task_fit(vec, i=0)` as a
compatibility alias with zero-based indices.

## Representations

Let `d` be the total number of right-hand and left-hand note/chord events, and
`n = sum(task.nNotes)` be the total number of individual notes. A chord is one
event but contains more than one note.

| Name | Representation | Mapping / decoder | Decision dimension |
|---|---|---|---|
| R1 | Direct | Partition-based pointwise mapping (`threshold_decoder`) | `d` |
| R2 | Modular homogeneous | Top-k truncation mapping (`topk_truncation_mapping`) | `5 * d` |
| R3 | Modular heterogeneous | Sequential selection without replacement (`sequential_selection_wo_replace`) | `n` |
| R4 | Indirect | Fixed VAE decoder, two dimensions per event (`decoder_latent`) | `2 * d` |
| R5 | Indirect | Fixed VAE decoder, one dimension per event (`decoder_latent`) | `d` |

These names and mappings follow the published paper repository. R3 preserves the
published sequential selection implementation for reproducibility.

`task.dim` holds the loaded event count; `task.get_dim()` returns the
representation's decision dimension. `task.nNotes` holds the number of notes in
each event, so R3 uses `task.get_dim() == sum(task.nNotes)`.

R4/R5 include the checkpoints in `PFMT/models`, use the existing mapping
`z = 6 * vec - 3`, and run on CPU by default. Use `device="cuda"`
when supported. Supply `model_path="my_checkpoint.pt"` for a compatible checkpoint
with the same architecture and latent dimension. Models are cached by path and
device and run in evaluation mode.

## Mini problems

Use `mode="mini"` for a maximum of 50 decision variables per task, or
`mode="mini-D"` for another positive integer limit. The default `mode="full"`
loads the complete score.

```python
problem = PFMT.FTask(case=1, representation="R2", mode="mini")
# Equivalent: mode="mini-50"

for task in problem.tasks:
    print(task.get_dim(), task.max_dim)
    print(task.musicSheet.offset_range, task.musicSheet.time_unit)

custom = PFMT.FTask(
    files=["my_score.musicxml"], representation="R3", mode="mini-100"
)
```

The limit applies to the combined right-hand and left-hand decision dimension.
PFMT starts at the earliest note onset and adds complete onset groups in time
order. A group includes every event starting at that time in either hand, so
chords and simultaneous hand events stay together. Selection stops before the
first group that would exceed the limit. The actual dimension can therefore be
smaller than the limit; if the first group cannot fit, loading raises
`ValueError` with the minimum required dimension.

The selected music keeps the original hand structure and timing. It does not
assign half the limit to each hand. Candidate vectors still follow
`[right-hand events, left-hand events]`, including unequal hand lengths or an
excerpt with only one active hand.

The representation determines each group's cost using the dimension rules
above. For example, R2 uses five variables per event while R3 uses one variable
per note. The same `mini-50` setting can select different excerpts with different
representations. To compare representations on identical music, use the same
previously selected score excerpt for each representation.

`task.mode` records the normalized mode (`"mini"` becomes `"mini-50"`), and
`task.max_dim` is the requested limit (`None` for full scores). `task.dim`,
`task.nNotes`, `task.Rdim`, and
`task.get_dim()` describe the selected excerpt. `task.musicSheet.R_offsets` and
`L_offsets` hold the event onsets, with `R_ends` and `L_ends` holding their end
times. `offset_range` gives the first and last selected note onsets, and
`time_unit` identifies seconds for PIG TXT scores or quarter-note units for
MusicXML. TXT exports from MusicXML retain quarter-note units and include a
`// Time unit: quarterLength` comment, which PFMT also reads when loading them.
Offsets keep their source values; they are not independently reset
for each hand. Selected notes retain their durations and may end after the last
selected onset.

## Customized problems

```python
custom = PFMT.FTask(
    files=["my_score_1.musicxml", "my_score_2.musicxml"],
    representation="R1",
)
```

Supply either `case` or `files`. A custom case may contain one or more scores.
Accepted inputs are PIG-format `.txt`, prepared `.npz`, and `.musicxml`, `.xml`,
or `.mxl` scores. For example, `files=["my_score.npz"]` loads an explicitly
supplied note-only cache.
Relative paths resolve from the caller's working directory. MusicXML scores use
the first part as the right hand and the second as the left hand; a single part
is treated as the right hand. Each hand supports at most five simultaneous notes.
Custom scores do not need existing fingering annotations.

Keep the existing custom-rule signature:

```python
def my_rules(notes, fingering, hand):
    # notes: MIDI pitches grouped by note/chord event
    # fingering: zero-based fingers in the same event structure
    # hand: "0" for right, "1" for left
    return 0.0

custom = PFMT.FTask(files=["my_score.musicxml"], rules=my_rules)
```

Each hand's rule cost is normalized by its number of events, then the costs are
added, preserving the existing fitness definition.

## Decode and save a solution

```python
task = problem.tasks[0]  # The same task selected by evaluate(vec, task_num=0)
candidate = rng.uniform(size=task.get_dim())
fingering, nRawFinger = task.decode(candidate)
fitness, penalty = task.fingering_difficulty(fingering, nRawFinger)
# Equivalent: fitness, penalty = task.evaluate(candidate)

task.save(fingering, filetype="txt", path="result.txt")
```

Decoded fingerings are integer keys for the 31 nonempty subsets of five fingers.
The score writer restores right/left hand ordering and writes the conventional
finger numbers. NPZ input can be saved as a new PIG-style TXT with the original
notes, identifiers, timing, and optimized fingers. Its omitted attack and release
velocities use defaults of `64` and `80`. Original finger labels cannot be
recovered from the cache.

TXT exports use a `// Event` comment when adjacent distinct events have the same
hand and onset. PFMT reads this optional marker to retain their original event
boundaries instead of merging them into one chord.

MusicXML input can also be saved with `filetype="musicxml"`. Writing MusicXML
requires a MusicXML input score; the note-only cache does not preserve complete
notation.
In mini mode, saving writes only the selected excerpt and its optimized
fingerings, with the selected notes' original timing and durations.

## Run an optimization example

The example evaluates shared random candidates, retains the best solution for
each task, and saves the fingerings. It is a minimal baseline for connecting your
own optimization algorithm to `evaluate`.

```bash
python optimization_example.py --case 1 --representation R1 --stopping-criterion evaluation --num-evals 100
python optimization_example.py --case 1 --representation R1 --stopping-criterion generation --num-gen 100
python optimization_example.py --case 1 --representation R2 --mode mini
python optimization_example.py --files score.musicxml --representation R3 --mode mini-100
python optimization_example.py --files score1.musicxml score2.musicxml --representation R2
python optimization_example.py --case 1 --representation R4 --model_path ./my_models/custom_checkpoint.pt
```

Omit `--model_path` to use the bundled R4/R5 checkpoint.
`--mode` defaults to `full`. The example reports each task's actual decision
dimension, requested mini limit, and selected onset range with its time unit.

`--stopping-criterion` selects the stopping limit:

- `generation` (default): run `--num-gen` complete generations (default `100`).
  Each generation samples one shared candidate and evaluates it on every task.
- `evaluation`: stop after exactly `--num-evals` task evaluations (default
  `100`). Each call to `problem.evaluate` counts once, so the final generation
  may be incomplete. The limit must be at least `problem.T` so every task gets
  a solution.

Only the selected limit controls stopping. For example, 100 generations for a
two-task case use 200 evaluations, while 100 evaluations complete 50 generations.
The example reports the actual count for the selected stopping criterion.
The underscore forms `--stopping_criterion`, `--num_gen`, and `--num_evals` are
also accepted, along with `--stop-criterion`.
