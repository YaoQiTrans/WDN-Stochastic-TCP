"""Screen no-burst transient stability for candidate operating states."""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

NUMERIC_THREADS_PER_WORKER = os.environ.get("WNTCP_NUMERIC_THREADS", "1")
for variable in ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = NUMERIC_THREADS_PER_WORKER

import pandas as pd

from wntcp.burst_scenarios import (
    event_and_sensor_names,
    file_sha256,
    simulate_transient_baseline,
)


ROOT = Path(__file__).resolve().parents[1]


def run(args: argparse.Namespace) -> None:
    inp_file = Path(args.inp).resolve()
    state_file = Path(args.states).resolve()
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    with state_file.open(encoding="utf-8") as stream:
        payload = json.load(stream)
    if payload["network_sha256"] != file_sha256(inp_file):
        raise ValueError("Operating states were built from a different INP file")
    requested_splits = {value.strip() for value in args.splits.split(",")}
    states = [state for state in payload["states"] if state["split"] in requested_splits]
    if args.scenario_limit:
        states = states[: args.scenario_limit]
    _, sensors = event_and_sensor_names(inp_file)
    tasks = [
        (str(inp_file), index, state, sensors)
        for index, state in enumerate(states)
    ]
    records = []
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(simulate_transient_baseline, task) for task in tasks]
        for completed, future in enumerate(as_completed(futures), start=1):
            (
                scenario_index,
                maximum_head_drift,
                minimum_pressure,
                warning_count,
                negative_pressure,
                runtime,
            ) = future.result()
            state = states[scenario_index]
            stable = bool(
                maximum_head_drift <= args.maximum_head_drift
                and minimum_pressure >= 0.0
                and not negative_pressure
            )
            records.append(
                {
                    "scenario": state["name"],
                    "split": state["split"],
                    "global_demand_multiplier": state["global_demand_multiplier"],
                    "pump_status": json.dumps(state["pump_status"], sort_keys=True),
                    "maximum_head_drift_m": maximum_head_drift,
                    "minimum_transient_pressure_m": minimum_pressure,
                    "warning_count": warning_count,
                    "negative_pressure_warning": negative_pressure,
                    "stable": stable,
                    "runtime_s": runtime,
                }
            )
            if completed % 10 == 0 or completed == len(tasks):
                print(f"Completed {completed}/{len(tasks)} baseline simulations", flush=True)
    frame = pd.DataFrame(records).sort_values(["split", "scenario"])
    frame.to_csv(output / "state_stability.csv", index=False)
    metadata = {
        "network": str(inp_file),
        "operating_states": str(state_file),
        "splits": sorted(requested_splits),
        "maximum_head_drift_m": args.maximum_head_drift,
        "workers": args.workers,
        "numeric_threads_per_worker": int(NUMERIC_THREADS_PER_WORKER),
        "wall_runtime_s": time.perf_counter() - started,
    }
    with (output / "run_metadata.json").open("w", encoding="utf-8") as stream:
        json.dump(metadata, stream, indent=2)
    print(frame.groupby("split").agg(
        scenarios=("scenario", "count"),
        stable=("stable", "sum"),
        drift_max=("maximum_head_drift_m", "max"),
        pressure_min=("minimum_transient_pressure_m", "min"),
    ).to_string())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inp", required=True)
    parser.add_argument("--states", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--splits", default="nominal,train,test")
    parser.add_argument("--maximum-head-drift", type=float, default=0.1)
    parser.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 1))
    parser.add_argument("--scenario-limit", type=int)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
