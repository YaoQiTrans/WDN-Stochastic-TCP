"""Compare the complete MILP, CG and SRCG on the principal paper instances."""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import gurobipy as gp
import numpy as np
import pandas as pd

from wntcp.burst_optimization import (
    solve_branch_and_cut, solve_full_formulation, solve_structure_reduced,
)
from wntcp.burst_scenarios import separability_tensor

ROOT = Path(__file__).resolve().parents[1]
BUDGETS = {"bwsn1": 23, "net3": 10}
SOLVERS = {"full": solve_full_formulation, "cg": solve_branch_and_cut,
           "srcg": solve_structure_reduced}


def run(args):
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / "runs.json").exists():
        raise FileExistsError("Choose a fresh output directory for a new benchmark")
    metadata = {"python": platform.python_version(), "platform": platform.platform(),
                "gurobi": gp.gurobi.version(), "arguments": vars(args)}
    records = []
    for network in args.networks.split(","):
        budget = BUDGETS[network]
        with np.load(ROOT / f"data/{network}/train.npz", allow_pickle=False) as data:
            indices = np.flatnonzero(data["splits"].astype(str) == "train")
            detected = data["detected"][indices]
            separability = separability_tensor(
                detected, data["amplitude"][indices], data["duration"][indices])
        for seed in map(int, args.seeds.split(",")):
            for algorithm in args.methods:
                print(f"START {network} seed={seed} {algorithm}", flush=True)
                solution = SOLVERS[algorithm](
                    detected, separability, budget, time_limit=args.time_limit,
                    solver_options={"Threads": args.threads, "Seed": seed, "MIPGap": 0.0})
                records.append({"network": network, "budget": budget,
                                "scenarios": len(indices), "algorithm": algorithm,
                                "seed": seed, "threads": args.threads, **solution})
                (output / "runs.json").write_text(
                    json.dumps({"metadata": metadata, "runs": records}, indent=2),
                    encoding="utf-8")
                pd.DataFrame(records).groupby(["network", "algorithm"]).agg(
                    runs=("seed", "count"), wall_median=("wall_runtime", "median"),
                    wall_min=("wall_runtime", "min"), wall_max=("wall_runtime", "max"),
                    maximum_gap=("mip_gap", "max"), objective_min=("objective", "min"),
                    objective_max=("objective", "max")).to_csv(output / "summary.csv")
                print(f"DONE objective={solution['objective']:.9f} gap={solution['mip_gap']} "
                      f"wall={solution['wall_runtime']:.3f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--networks", default="bwsn1,net3")
    parser.add_argument("--methods", nargs="+", choices=tuple(SOLVERS), default=["cg", "srcg"])
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--time-limit", type=float, default=300.0)
    parser.add_argument("--output", required=True)
    run(parser.parse_args())
