"""Evaluate every integer sensor budget for the burst placement models."""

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
)
from wntcp.burst_scenarios import separability_tensor


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRAIN = ROOT / "data/bwsn1/train.npz"
DEFAULT_TEST = ROOT / "data/bwsn1/test.npz"
DEFAULT_OUTPUT = ROOT / "output/bwsn1/budget"


def _load(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as retained:
        return {key: retained[key].copy() for key in retained.files}


def _metrics(losses: np.ndarray, floors: np.ndarray) -> dict:
    excess = losses - floors
    return {
        "mean_loss": float(losses.mean()),
        "maximum_loss": int(losses.max()),
        "mean_excess": float(excess.mean()),
        "maximum_excess": int(excess.max()),
    }


def run(args: argparse.Namespace) -> None:
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    results_file = output / "budget_sensitivity.csv"
    layouts_file = output / "budget_layouts.json"
    train_data = _load(Path(args.train_library).resolve())
    test_data = _load(Path(args.test_library).resolve())
    if train_data["events"].astype(str).tolist() != test_data["events"].astype(str).tolist():
        raise ValueError("Training and test event catalogs do not match")
    if train_data["sensors"].astype(str).tolist() != test_data["sensors"].astype(str).tolist():
        raise ValueError("Training and test sensor catalogs do not match")
    train_separability = separability_tensor(
        train_data["detected"], train_data["amplitude"], train_data["duration"]
    )
    test_separability = separability_tensor(
        test_data["detected"], test_data["amplitude"], test_data["duration"]
    )
    splits = train_data["splits"].astype(str)
    nominal = np.flatnonzero(splits == "nominal")
    train = np.flatnonzero(splits == "train")
    if len(nominal) != 1:
        raise ValueError("One nominal scenario is required")
    sensors = train_data["sensors"].astype(str).tolist()
    train_floors = full_observation_losses(
        train_separability[train]
    )
    test_floors = full_observation_losses(test_separability)
    budgets = [int(value) for value in args.budgets.split(",")]
    records = []
    layouts = []
    completed_budgets = set()
    if args.resume and results_file.exists() and layouts_file.exists():
        models = {"event_nominal", "event_expected"}
        saved_rows = pd.read_csv(results_file)
        saved_layouts = json.loads(layouts_file.read_text())
        expected = {(model, split) for model in models for split in ("train", "test")}
        for budget, group in saved_rows.groupby("budget"):
            selected = [row for row in saved_layouts if row["budget"] == budget]
            if (set(zip(group["model"], group["split"])) == expected
                    and {row["model"] for row in selected} == models):
                completed_budgets.add(budget)
                records.extend(group.to_dict("records"))
                layouts.extend(selected)
    for budget in budgets:
        if budget in completed_budgets:
            print(f"Skipped completed budget {budget}", flush=True)
            continue
        solutions = [
            (
                "event_nominal",
                solve_l_shaped(
                    train_separability[nominal],
                    budget,
                    time_limit=args.time_limit,
                ),
            ),
            (
                "event_expected",
                solve_l_shaped(
                    train_separability[train],
                    budget,
                    time_limit=args.time_limit,
                ),
            ),
        ]
        for label, solution in solutions:
            chosen = solution["chosen_indices"]
            train_losses = event_losses(
                train_separability[train], chosen
            )
            test_losses = event_losses(test_separability, chosen)
            for split, losses, floors in [
                ("train", train_losses, train_floors),
                ("test", test_losses, test_floors),
            ]:
                records.append(
                    {
                        "budget": budget,
                        "model": label,
                        "split": split,
                        **_metrics(losses, floors),
                        "solve_runtime_s": solution["runtime"],
                        "mip_gap": solution["mip_gap"],
                        "status": solution["status"],
                    }
                )
            layouts.append(
                {
                    "budget": budget,
                    "model": label,
                    "identification_criterion": solution["identification_criterion"],
                    "objective": solution["objective"],
                    "mip_gap": solution["mip_gap"],
                    "solver_options": solution["solver_options"],
                    "chosen_sensors": [sensors[index] for index in chosen],
                }
            )
        pd.DataFrame(records).to_csv(results_file, index=False)
        with layouts_file.open("w", encoding="utf-8") as stream:
            json.dump(layouts, stream, indent=2)
        print(f"Completed budget {budget}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-library", default=str(DEFAULT_TRAIN))
    parser.add_argument("--test-library", default=str(DEFAULT_TEST))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--budgets", default=",".join(str(value) for value in range(1, 28)))
    parser.add_argument("--time-limit", type=float, default=3600.0)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
