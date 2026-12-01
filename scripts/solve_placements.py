"""Solve the principal burst-identification sensor-placement models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from wntcp.burst_optimization import (
    event_losses,
    full_observation_losses,
    solve_l_shaped,
    solve_nominal_saturation_budget,
)
from wntcp.packed_distinctions import library_distinctions


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LIBRARY = ROOT / "data/bwsn1/train.npz"
DEFAULT_OUTPUT = ROOT / "output/bwsn1/main"
MODEL_LABELS = ("event_nominal", "event_expected")


def _metrics(losses: np.ndarray, floors: np.ndarray) -> dict:
    return {
        "mean_loss": float(losses.mean()),
        "maximum_loss": int(losses.max()),
        "mean_excess_over_full_observation": float((losses - floors).mean()),
        "maximum_excess_over_full_observation": int((losses - floors).max()),
    }


def run(args: argparse.Namespace) -> None:
    library = Path(args.library).resolve()
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    with np.load(library, allow_pickle=False) as retained:
        detected = retained["detected"].copy()
        amplitude = retained["amplitude"].copy()
        duration = retained["duration"].copy()
        events = retained["events"].astype(str).tolist()
        sensors = retained["sensors"].astype(str).tolist()
        scenario_names = retained["scenarios"].astype(str).tolist()
        splits = retained["splits"].astype(str)
    separability = library_distinctions(detected, amplitude, duration)
    nominal_indices = np.flatnonzero(splits == "nominal")
    train_indices = np.flatnonzero(splits == "train")
    if len(nominal_indices) != 1 or not len(train_indices):
        raise ValueError("The library must contain one nominal and at least one training scenario")
    nominal = nominal_indices.tolist()
    train = train_indices.tolist()

    saturation = solve_nominal_saturation_budget(
        separability[nominal], time_limit=args.time_limit
    )
    if args.saturation_only:
        payload = {
            "library": Path(args.library).as_posix(),
            "n_events": len(events),
            "n_sensors": len(sensors),
            "nominal_saturation_budget": len(saturation["chosen_indices"]),
            "saturation_budget_solution": saturation,
        }
        with (output / "saturation_budget.json").open("w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2)
        print(
            "Nominal saturation budget: "
            f"{payload['nominal_saturation_budget']}"
        )
        return
    if args.budget_fraction is not None:
        if args.budget is not None or not 0 < args.budget_fraction <= 1:
            raise ValueError("Specify one budget or a saturation fraction in (0,1]")
        if saturation["status"] != 2:
            raise RuntimeError("A proven saturation budget is required for a fractional budget")
        budget = max(1,int(np.floor(args.budget_fraction*len(saturation["chosen_indices"])+0.5)))
    else:
        budget = args.budget if args.budget is not None else len(saturation["chosen_indices"])
    solutions = []
    solver_options = {"MIPGap": 0.0, "Threads": 4, "Seed": 0}
    for label in args.models:
        indices = nominal if label.endswith("nominal") else train
        print(f"Solving {label}: {len(indices)} scenarios, budget {budget}", flush=True)
        solution = solve_l_shaped(
            separability[indices], budget, time_limit=args.time_limit,
            solver_options=solver_options,
        )
        solutions.append(solution)
    all_indices = nominal + train
    floors = full_observation_losses(separability[all_indices])
    records = []
    for label, solution in zip(args.models, solutions):
        chosen = solution["chosen_indices"]
        losses = event_losses(separability[all_indices], chosen)
        for local, source_index in enumerate(all_indices):
            records.append(
                {
                    "model": label,
                    "scenario": scenario_names[source_index],
                    "split": splits[source_index],
                    "loss": int(losses[local]),
                    "full_observation_loss": int(floors[local]),
                    "excess_loss": int(losses[local] - floors[local]),
                }
            )
        solution["label"] = label
        solution["chosen_sensors"] = [sensors[index] for index in chosen]
        solution["training_metrics"] = _metrics(
            losses[1:], floors[1:]
        )
        solution["nominal_loss"] = int(losses[0])
    pd.DataFrame(records).to_csv(output / "training_cross_evaluation.csv", index=False)
    payload = {
        "library": Path(args.library).as_posix(),
        "n_events": len(events),
        "n_sensors": len(sensors),
        "n_training_scenarios": len(train),
        "budget": budget,
        "algorithm": "l_shaped",
        "identification_criterion": "distinguished_from_every_other_event",
        "solver_options": solver_options,
        "saturation_budget_solution": saturation,
        "solutions": solutions,
    }
    with (output / "solutions.json").open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2)
    print(
        f"Placement budget: {budget}. Nominal saturation budget: "
        f"{len(saturation['chosen_indices'])}"
    )
    print(pd.DataFrame([
        {"model": solution["label"], "sensors": len(solution["chosen_indices"]), **solution["training_metrics"]}
        for solution in solutions
    ]).to_string(index=False))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", default=str(DEFAULT_LIBRARY))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--budget", type=int)
    parser.add_argument("--budget-fraction", type=float, help="Fraction of the proven nominal saturation budget")
    parser.add_argument("--time-limit", type=float, default=3600.0)
    parser.add_argument("--models", nargs="+", choices=MODEL_LABELS, default=MODEL_LABELS,
                        help="Placement models to optimize (default: both)")
    parser.add_argument("--saturation-only", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
