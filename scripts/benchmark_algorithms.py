"""Compare the complete MILP and the L-shaped algorithm at the principal budgets."""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import gurobipy as gp
import numpy as np
import pandas as pd

from wntcp.burst_optimization import (
    NoIncumbent,
    event_losses,
    solve_l_shaped,
    solve_full_formulation,
)
from wntcp.packed_distinctions import library_distinctions

ROOT = Path(__file__).resolve().parents[1]
BUDGETS = {"net2": 7, "net3": 10, "bwsn1": 23, "balerma": 143}
SOLVERS = {"full": solve_full_formulation, "l_shaped": solve_l_shaped}


def run(args):
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / "runs.json").exists():
        raise FileExistsError("Choose a fresh output directory for a new benchmark")
    metadata = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "gurobi": gp.gurobi.version(),
        "arguments": vars(args),
        "identification_criterion": "distinguished_from_every_other_event",
    }
    records = []
    for network in args.networks.split(","):
        budget = BUDGETS[network]
        with np.load(ROOT / f"data/{network}/train.npz", allow_pickle=False) as data:
            indices = np.flatnonzero(data["splits"].astype(str) == "train")
            detected = data["detected"][indices]
            separability = library_distinctions(
                detected, data["amplitude"][indices], data["duration"][indices]
            )
        with np.load(ROOT / f"data/{network}/test.npz", allow_pickle=False) as data:
            test_separability = library_distinctions(
                data["detected"], data["amplitude"], data["duration"]
            )
        for seed in map(int, args.seeds.split(",")):
            for algorithm in args.methods:
                print(f"START {network} seed={seed} {algorithm}", flush=True)
                options = {"Threads": args.threads, "Seed": seed, "MIPGap": 0.0}
                if args.memory_limit:
                    options["MemLimit"] = args.memory_limit
                start = time.perf_counter()
                try:
                    solution = SOLVERS[algorithm](
                        separability,
                        budget,
                        time_limit=args.time_limit,
                        solver_options=options,
                    )
                except (NoIncumbent, gp.GurobiError, MemoryError) as error:
                    if (
                        isinstance(error, gp.GurobiError)
                        and error.errno != gp.GRB.Error.OUT_OF_MEMORY
                    ):
                        raise
                    solution = {
                        "status": getattr(error, "status", gp.GRB.MEM_LIMIT),
                        "reason": str(error) or "Memory exhausted",
                        "objective": None,
                        "objective_bound": getattr(error, "bound", None),
                        "mip_gap": None,
                        "wall_runtime": time.perf_counter() - start,
                        "solver_options": options,
                    }
                else:
                    evaluated = event_losses(separability, solution["chosen_indices"])
                    evaluated_loss = float(evaluated.mean())
                    if solution["objective"] < evaluated_loss - 1e-6 or (
                        solution["status"] == gp.GRB.OPTIMAL
                        and abs(evaluated_loss - solution["objective"]) > 1e-6
                    ):
                        raise AssertionError(
                            "Solver objective differs from direct event evaluation"
                        )
                    solution["evaluated_training_loss"] = evaluated_loss
                    test_losses = event_losses(
                        test_separability, solution["chosen_indices"]
                    )
                    solution.update(
                        test_mean_loss=float(test_losses.mean()),
                        test_scenario_losses=test_losses.tolist(),
                    )
                records.append(
                    {
                        "network": network,
                        "budget": budget,
                        "scenarios": len(indices),
                        "algorithm": algorithm,
                        "seed": seed,
                        "threads": args.threads,
                        **solution,
                    }
                )
                (output / "runs.json").write_text(
                    json.dumps({"metadata": metadata, "runs": records}, indent=2),
                    encoding="utf-8",
                )
                pd.DataFrame(records).groupby(["network", "algorithm"]).agg(
                    runs=("seed", "count"),
                    wall_median=("wall_runtime", "median"),
                    wall_min=("wall_runtime", "min"),
                    wall_max=("wall_runtime", "max"),
                    maximum_gap=("mip_gap", "max"),
                    objective_min=("objective", "min"),
                    objective_max=("objective", "max"),
                ).to_csv(output / "summary.csv")
                print(
                    f"DONE objective={solution['objective']} gap={solution['mip_gap']} "
                    f"wall={solution['wall_runtime']:.3f}s",
                    flush=True,
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--networks", default="net2,net3,bwsn1")
    parser.add_argument(
        "--methods", nargs="+", choices=tuple(SOLVERS), default=["l_shaped"]
    )
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--time-limit", type=float, default=300.0)
    parser.add_argument("--output", required=True)
    parser.add_argument("--memory-limit", type=float, help="Gurobi memory limit in GB")
    run(parser.parse_args())
