# Pressure sensor placement for burst identification under operating uncertainty

Code and data for the manuscript by Yao Qi, Guoer Chen, Qi Cao, and Gang Ren.
The model selects a fixed pressure-sensor layout under a budget and minimizes
expected unresolved burst events across hydraulic operating states.

The repository implements three placement models: pairwise nominal, event
nominal, and event expected. The expected-loss model can be solved by the
complete MILP, constraint generation (CG), or structure-reduced constraint
generation (SRCG).

## Repository layout

The two public code directories have separate roles:

| Directory | Role | When to use it |
|---|---|---|
| `wntcp/` | Reusable scientific implementation: hydraulic features, placement models and constraint reduction | Import its functions or modify the model and algorithms |
| `scripts/` | Command-line workflows: read inputs, call `wntcp`, and write experiment results | Run the placement, evaluation, sensitivity and algorithm-comparison experiments |

```text
WN-TCP/
  wntcp/                  Four Python files: package entry and three scientific modules
  scripts/                Ten experiment and data-preparation entry points
  data/bwsn1/, data/net3/  Network inputs, operating states and signature libraries
  results/bwsn1/, results/net3/  Recorded placement and sensitivity results
  results/algorithms/     Recorded full-MILP, CG and SRCG comparisons
  experiments.ini         Named paper experiments and their parameters
  requirements-reproduce.txt  Library versions used in the experiments
  pyproject.toml          Python package installation and dependencies
  README.md               Installation, code map and reproduction commands
  LICENSE                 MIT license and upstream network-input notice
  .gitignore              Local files excluded from version control
```

All files listed above belong in the public repository. `.gitignore` excludes
the manuscript workspace `latex/`, author tools in `local/`, regenerated outputs
in `output/`, Python build files, local environments and solver license files.
The supplied `results/` directory contains the paper's reference results;
new runs write to `output/`.

## Install

The recorded experiments used Python 3.9.25 and Gurobi 12.0.3.
Create or activate a Python 3.9 environment, then run from the project root:

```sh
python -m pip install -r requirements-reproduce.txt
python -m pip install --no-deps --no-build-isolation -e .
```

Optimization requires a Gurobi license supporting the model sizes.

## Run

Run commands from the project root. List the configured jobs:

```sh
python scripts/run_experiments.py --list
```

Evaluate the recorded layouts on the supplied test data:

```sh
python scripts/evaluate_placements.py --library data/bwsn1/test.npz --solutions results/bwsn1/solutions.json --output output/bwsn1/evaluation
python scripts/evaluate_placements.py --library data/net3/test.npz --solutions results/net3/solutions.json --output output/net3/evaluation
```

Optimize the three placement models and evaluate their layouts on the test library:

```sh
python scripts/run_experiments.py solve_bwsn1 evaluate_bwsn1
python scripts/run_experiments.py solve_net3 evaluate_net3
```

Other paper experiments:

| Job | Experiment |
|---|---|
| `budget_bwsn1`, `budget_net3` | Sensor budgets 1–27 and 8–11 |
| `training_bwsn1`, `training_net3` | Stratified training subsets of sizes 6, 12, ..., 54 |
| `benchmark_cg_srcg` | CG and SRCG, three seeds per network |
| `benchmark_full` | Complete MILP, three seeds per network |

New outputs go to `output/`. Recorded paper results are in
`results/`. Use `--dry-run` to display a job's command without executing it.
Benchmark jobs write the layouts and all seed-level measurements to `runs.json`,
with grouped statistics in `summary.csv`.

Each script also accepts `--help` and can be run directly with custom parameters.
The named jobs in `experiments.ini` specify the paper settings.

## Data and experimental settings

| Network | Candidate sensors | Burst events | Training states | Test states | Principal budget |
|---|---:|---:|---:|---:|---:|
| BWSN1 | 126 | 106 | 54 | 54 | 23 |
| Net3 | 91 | 86 | 54 | 54 | 10 |

`data/<network>/train.npz` contains one nominal state and 54 training
states; `test.npz` contains 54 independent test states. The arrays contain
detection flags, amplitudes, durations, event/sensor/scenario names, splits and
completion masks. Optimization uses these included features directly.

`data/<network>/states.json` contains the retained operating states. Six demand multipliers
(0.75, 0.85, 0.95, 1.05, 1.15, 1.25) are combined with spatial lognormal demand
fields of log standard deviation 0.10 and correlation length 0.20 of the network
coordinate diameter. BWSN1 uses nine half-hour snapshots from 0 to 4 h. Net3
retains nine fields per multiplier at time zero after no-burst transient screening.
Training and test states use separate random seeds recorded in the state files.

TSNet simulations use wave speed 1200 m/s, duration 8 s, burst start 0.5 s and
burst development time 1 s. Burst coefficients are 0.002 (BWSN1) and 0.010
(Net3); the Net3 coefficient-selection results cited in the paper are retained
in `results/net3/burst_coefficient_screen.csv`. The detection threshold
is 5 m; amplitude and duration distinction tolerances are 3.5 m and 1 s.

The jobs `rebuild_bwsn1_train`, `rebuild_bwsn1_test`, `rebuild_net3_train`, and
`rebuild_net3_test` regenerate signatures from the retained states. The upstream
scripts in `scripts/` also generate, screen and select operating states.
These hydraulic runs are not required to optimize layouts using the included data.

Training-subset experiments use equal representation of the six demand
multipliers, ten repetitions below size 54, and base seeds 20260721 (BWSN1)
and 20260722 (Net3). The full
training set is solved once. Budget and training-subset experiments use CG,
as in the recorded experiments; the main placement command defaults to SRCG.

The algorithm comparison uses Gurobi seeds 0, 1, 2, four threads and a zero target
optimality gap. Limits are 3600 s per full-MILP solve and 300 s per CG/SRCG solve.
The six full-MILP runs can use up to six solver hours. Historical timings were
measured on Windows with an Intel Core i9-13900HX and approximately 32 GB RAM.
Total time includes preprocessing, model construction and optimization, and
excludes feature loading and distinction-tensor construction.

## Scientific modules and experiment entry points

The scientific implementation in `wntcp/` consists of:

| Module | Contents |
|---|---|
| `burst_scenarios.py` | Operating-state generation, transient simulations and scenario-dependent distinction information |
| `burst_optimization.py` | Event-loss evaluation, the three placement models, and full-MILP, CG and SRCG solvers |
| `burst_reduction.py` | Bit-set representation and exact removal of duplicate and dominated supports |
| `__init__.py` | Package description; makes `wntcp` importable |

The flat `scripts/` directory contains the following workflows:

| Script | Purpose |
|---|---|
| `run_experiments.py` | Run named jobs from `experiments.ini` |
| `solve_placements.py` | Optimize the three principal placement models |
| `evaluate_placements.py` | Evaluate saved layouts on held-out test states |
| `benchmark_algorithms.py` | Compare the full MILP, CG and SRCG across solver seeds |
| `budget_sensitivity.py` | Repeat placement and test evaluation across sensor budgets |
| `training_stability.py` | Repeat optimization using stratified training subsets |
| `build_operating_states.py` | Generate candidate hydraulic operating states |
| `screen_operating_states.py` | Simulate no-burst transients and screen candidate states for stability |
| `select_operating_states.py` | Select a balanced set of stable states from the screening results |
| `build_signatures.py` | Simulate bursts for the retained states and save their feature libraries |

The data-preparation sequence is `build_operating_states.py` →
`screen_operating_states.py` → `select_operating_states.py` →
`build_signatures.py`. The supplied `data/` files let readers start directly
with placement, evaluation and algorithm comparisons. The `rebuild_*` named
jobs regenerate signatures from the supplied retained states.

## Recorded data and results

Each network's data directory contains its INP network file, source README,
`states.json`, `train.npz`, and `test.npz`. Each results directory contains the
principal layouts (`solutions.json`), test summaries and per-state losses,
training cross-evaluation, budget layouts and metrics, and training-subset
records, summary and metadata. Net3 also has the three-row coefficient-selection
table. The algorithm directory contains `full_runs.json`, `full_summary.csv`,
`cg_srcg_runs.json`, and `cg_srcg_summary.csv`; all 18 formal runs are retained.

## License and citation

Original code uses the [MIT license](LICENSE). The same file also contains the
upstream TSNet license notice for the two network inputs. Their sources are
documented in each network's data README.

Cite the accompanying manuscript, *Pressure sensor placement for burst
identification under operating uncertainty* (Yao Qi, Guoer Chen, Qi Cao, and
Gang Ren). Publication details will be added after publication. The support
reduction builds on Qi, Cao and Ren (2026), *Accelerating the solution of sparse
test collection problems with a virtual null item*, Computers & Operations
Research 196, 107707, https://doi.org/10.1016/j.cor.2026.107707.
