# Stochastic optimization of pressure sensor placement for burst identification in water distribution networks

Code and data for the manuscript by Yao Qi.

The stochastic test cover model selects one pressure sensor layout before the operating conditions are known. For a given sensor budget, it minimizes the expected number of burst locations the layout cannot uniquely identify, weighting each operating scenario by its probability. The experiments compare a layout selected under nominal demand with one selected across 54 training scenarios, then evaluate both on the same 54 independent test scenarios.

## Getting started

The experiments used Python 3.9.25 and Gurobi 12.0.3. From the repository root, install the recorded dependencies and the local package.

```sh
python -m pip install -r requirements.txt
python -m pip install --no-deps --no-build-isolation -e .
```

Evaluate the two recorded Net2 layouts directly from the supplied pressure features.

```sh
python scripts/evaluate_placements.py --library data/net2/test.npz --solutions results/net2/solutions.json --output output/net2/evaluation
```

With seven sensors, the nominal and stochastic layouts leave an average of **11.96** and **9.37** burst locations unresolved. To select the layouts again, run the following command with a Gurobi license that supports the model size.

```sh
python scripts/run_experiments.py solve_net2 evaluate_net2
```

## Reproducing the experiments

| Paper experiment | Named jobs in `experiments.ini` |
| --- | --- |
| Main layouts and test losses | `solve_net2 evaluate_net2`, `solve_net3 evaluate_net3`, `solve_bwsn1 evaluate_bwsn1`, `solve_balerma evaluate_balerma` |
| Complete MILP and L-shaped algorithm on Net2, Net3 and BWSN1 | `benchmark_full`, `benchmark_l_shaped` |
| Complete MILP and L-shaped algorithm on Balerma | `benchmark_balerma_full`, `benchmark_balerma_l_shaped` |
| Sensor budget sensitivity | `budget_bwsn1`, `budget_net3` |
| Training sample sensitivity | `training_bwsn1`, `training_net3` |

Pass job names to `python scripts/run_experiments.py`. Use `--list` to see all jobs or `--dry-run` to inspect their commands. New results go to `output/`.

To measure how often a sensor’s ability to distinguish two burst locations changes between nominal demand and each training scenario, run the following command with the network’s training library.

```sh
python scripts/scenario_variability.py --library data/net2/train.npz --output output/net2/variability
```

## Files and results

- `wntcp/` implements the transient pressure features, the complete MILP and the L-shaped algorithm. The algorithm removes redundant distinguishing sets, groups identical losses and generates group optimality cuts. The C++ routines used for Balerma are in `wntcp/native/`.
- `scripts/` contains the command-line programs for data preparation, placement, evaluation and sensitivity experiments.
- `data/` contains the network inputs, operating states and pressure features. The supplied features are sufficient for all placement experiments. [Data sources, archive format and hydraulic reproduction](data/README.md)
- `results/<network>/` contains the recorded layouts and changes in distinguishability relative to nominal demand. The prefix `oos_` means *out-of-sample*. In `oos_scenario_losses.csv`, each row gives one layout’s loss on one of the 54 independent test scenarios. In `oos_summary.csv`, each row summarizes one layout across all 54 scenarios. BWSN1 and Net3 also include the budget and training-sample results.
- `results/algorithms/benchmark_runs.csv` contains one row per network, method and solver seed, including model sizes and generated cuts. Timings cover model construction, loss aggregation where applicable, and optimization. On Balerma, all three full MILP runs reached the solver memory limit before returning a feasible layout. [Benchmark records](results/algorithms/benchmark_runs.csv)

Original code is released under the MIT license. Upstream notices accompany the network inputs and adapted numerical routines. [License](LICENSE)
