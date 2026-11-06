"""Evaluate expected-model stability under stratified training subsets."""

from __future__ import annotations

import argparse
import json
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from wntcp.burst_optimization import (
    event_losses,
    full_observation_losses,
    solve_branch_and_cut,
)
from wntcp.burst_scenarios import separability_tensor


ROOT = Path(__file__).resolve().parents[1]


def _load_library(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as retained:
        return {key: retained[key].copy() for key in retained.files}


def _jaccard(first: list[int], second: list[int]) -> float:
    first_set = set(first)
    second_set = set(second)
    union = first_set | second_set
    return len(first_set & second_set) / len(union) if union else 1.0


def _strata(
    states_file: Path,
    scenario_names: list[str],
) -> list[list[int]]:
    with states_file.open(encoding="utf-8") as stream:
        payload = json.load(stream)
    state_by_name = {state["name"]: state for state in payload["states"]}
    grouped: dict[float, list[int]] = {}
    for index, name in enumerate(scenario_names):
        state = state_by_name.get(name)
        if state is None:
            raise ValueError(f"Scenario {name} is missing from the operating-state file")
        multiplier = float(state["global_demand_multiplier"])
        grouped.setdefault(multiplier, []).append(index)
    strata = [grouped[key] for key in sorted(grouped)]
    sizes = {len(indices) for indices in strata}
    if len(sizes) != 1:
        raise ValueError("Demand strata must contain the same number of scenarios")
    return strata


def _sample_strata(
    strata: list[list[int]],
    scenario_count: int,
    repeat: int,
    base_seed: int,
) -> tuple[list[int], int]:
    if scenario_count % len(strata):
        raise ValueError("Each scenario count must be divisible by the number of strata")
    per_stratum = scenario_count // len(strata)
    if per_stratum > len(strata[0]):
        raise ValueError("The requested subset exceeds the available scenarios")
    sample_seed = base_seed + 1000 * scenario_count + repeat
    if per_stratum == len(strata[0]):
        return sorted(index for group in strata for index in group), sample_seed
    rng = np.random.default_rng(sample_seed)
    selected = []
    for group in strata:
        selected.extend(rng.choice(group, size=per_stratum, replace=False).tolist())
    return sorted(int(index) for index in selected), sample_seed


def _summary(frame: pd.DataFrame) -> pd.DataFrame:
    records = []
    for scenario_count, group in frame.groupby("scenario_count", sort=True):
        layouts = [
            [int(value) for value in text.split(",") if value]
            for text in group["chosen_indices"]
        ]
        pairwise = [_jaccard(a, b) for a, b in combinations(layouts, 2)]
        records.append(
            {
                "scenario_count": int(scenario_count),
                "repeats": len(group),
                "test_mean_loss_mean": group["test_mean_loss"].mean(),
                "test_mean_loss_std": group["test_mean_loss"].std(ddof=0),
                "test_mean_loss_min": group["test_mean_loss"].min(),
                "test_mean_loss_max": group["test_mean_loss"].max(),
                "test_mean_regret_mean": group["test_mean_regret"].mean(),
                "test_mean_regret_max": group["test_mean_regret"].max(),
                "jaccard_to_full_mean": group["jaccard_to_full"].mean(),
                "jaccard_to_full_min": group["jaccard_to_full"].min(),
                "pairwise_jaccard_mean": float(np.mean(pairwise)) if pairwise else 1.0,
                "runtime_mean_s": group["runtime_s"].mean(),
                "maximum_mip_gap": group["mip_gap"].max(),
            }
        )
    return pd.DataFrame(records)


def run(args: argparse.Namespace) -> None:
    started = time.perf_counter()
    train_path = Path(args.train_library).resolve()
    test_path = Path(args.test_library).resolve()
    states_path = Path(args.states).resolve()
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    raw_file = output / "training_scenario_stability.csv"

    train_data = _load_library(train_path)
    test_data = _load_library(test_path)
    events = train_data["events"].astype(str).tolist()
    sensors = train_data["sensors"].astype(str).tolist()
    if events != test_data["events"].astype(str).tolist():
        raise ValueError("Training and test event catalogs do not match")
    if sensors != test_data["sensors"].astype(str).tolist():
        raise ValueError("Training and test sensor catalogs do not match")

    splits = train_data["splits"].astype(str)
    train_source = np.flatnonzero(splits == "train")
    if len(train_source) == 0:
        raise ValueError("The training library contains no training scenarios")
    train_names = train_data["scenarios"].astype(str)[train_source].tolist()
    strata = _strata(states_path, train_names)
    counts = [int(value) for value in args.scenario_counts.split(",")]
    if len(set(counts)) != len(counts):
        raise ValueError("Scenario counts must be unique")
    if max(counts) != len(train_source):
        raise ValueError("The scenario-count grid must include the full training set")

    train_detected = train_data["detected"][train_source]
    train_separability = separability_tensor(
        train_detected,
        train_data["amplitude"][train_source],
        train_data["duration"][train_source],
    )
    test_detected = test_data["detected"]
    test_separability = separability_tensor(
        test_detected,
        test_data["amplitude"],
        test_data["duration"],
    )
    train_floors = full_observation_losses(train_detected, train_separability)
    test_floors = full_observation_losses(test_detected, test_separability)

    full_solution = solve_branch_and_cut(
        train_detected,
        train_separability,
        args.budget,
        time_limit=args.time_limit,
    )
    full_layout = full_solution["chosen_indices"]
    full_test_losses = event_losses(test_detected, test_separability, full_layout)
    full_test_mean = float(full_test_losses.mean())

    rows = []
    completed: set[tuple[int, int]] = set()
    if args.resume and raw_file.exists():
        existing = pd.read_csv(raw_file)
        rows = existing.to_dict("records")
        completed = {
            (int(row["scenario_count"]), int(row["repeat"])) for row in rows
        }

    for scenario_count in counts:
        repeats = [0] if scenario_count == len(train_source) else range(args.repeats)
        for repeat in repeats:
            key = (scenario_count, repeat)
            if key in completed:
                print(
                    f"Skipped scenario_count={scenario_count}, repeat={repeat}",
                    flush=True,
                )
                continue
            selected, sample_seed = _sample_strata(
                strata, scenario_count, repeat, args.base_seed
            )
            if scenario_count == len(train_source):
                solution = full_solution
            else:
                solution = solve_branch_and_cut(
                    train_detected[selected],
                    train_separability[selected],
                    args.budget,
                    time_limit=args.time_limit,
                    warm_start=full_layout,
                )
            chosen = solution["chosen_indices"]
            sample_losses = event_losses(
                train_detected[selected], train_separability[selected], chosen
            )
            full_train_losses = event_losses(
                train_detected, train_separability, chosen
            )
            test_losses = event_losses(test_detected, test_separability, chosen)
            row = {
                "scenario_count": scenario_count,
                "repeat": repeat,
                "sample_seed": sample_seed,
                "budget": args.budget,
                "sample_mean_loss": float(sample_losses.mean()),
                "full_train_mean_loss": float(full_train_losses.mean()),
                "full_train_mean_excess": float(
                    (full_train_losses - train_floors).mean()
                ),
                "test_mean_loss": float(test_losses.mean()),
                "test_mean_excess": float((test_losses - test_floors).mean()),
                "test_maximum_loss": int(test_losses.max()),
                "test_mean_regret": float(test_losses.mean() - full_test_mean),
                "jaccard_to_full": _jaccard(chosen, full_layout),
                "sensor_overlap_with_full": len(set(chosen) & set(full_layout)),
                "runtime_s": solution["runtime"],
                "wall_runtime_s": solution["wall_runtime"],
                "mip_gap": solution["mip_gap"],
                "status": solution["status"],
                "initial_pair_rows": solution["initial_pair_rows"],
                "lazy_cuts": solution["lazy_cuts"],
                "sample_indices": ",".join(str(index) for index in selected),
                "sample_scenarios": ",".join(train_names[index] for index in selected),
                "chosen_indices": ",".join(str(index) for index in chosen),
                "chosen_sensors": ",".join(sensors[index] for index in chosen),
            }
            rows.append(row)
            completed.add(key)
            pd.DataFrame(rows).sort_values(
                ["scenario_count", "repeat"]
            ).to_csv(raw_file, index=False)
            print(
                f"Completed scenario_count={scenario_count}, repeat={repeat}, "
                f"test_mean_loss={row['test_mean_loss']:.3f}",
                flush=True,
            )

    frame = pd.DataFrame(rows).sort_values(["scenario_count", "repeat"])
    summary = _summary(frame)
    summary.to_csv(output / "training_scenario_stability_summary.csv", index=False)
    metadata = {
        "train_library": str(train_path),
        "test_library": str(test_path),
        "operating_states": str(states_path),
        "n_events": len(events),
        "n_sensors": len(sensors),
        "available_training_scenarios": len(train_source),
        "test_scenarios": len(test_detected),
        "demand_strata": len(strata),
        "scenarios_per_stratum": len(strata[0]),
        "scenario_counts": counts,
        "repeats": args.repeats,
        "budget": args.budget,
        "base_seed": args.base_seed,
        "time_limit_s": args.time_limit,
        "reference_layout": [sensors[index] for index in full_layout],
        "reference_test_mean_loss": full_test_mean,
        "elapsed_s": time.perf_counter() - started,
    }
    with (output / "training_metadata.json").open("w", encoding="utf-8") as stream:
        json.dump(metadata, stream, indent=2)
    print(summary.to_string(index=False), flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-library", required=True)
    parser.add_argument("--test-library", required=True)
    parser.add_argument("--states", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--budget", type=int, required=True)
    parser.add_argument(
        "--scenario-counts", default="6,12,18,24,30,36,42,48,54"
    )
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--base-seed", type=int, default=20260721)
    parser.add_argument("--time-limit", type=float, default=3600.0)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
