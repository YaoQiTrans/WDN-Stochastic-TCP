"""Build a resumable transient burst-signature library."""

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

import numpy as np
import pandas as pd

from wntcp.burst_scenarios import (
    AMPLITUDE_TOLERANCE_M,
    BURST_COEFFICIENT,
    BURST_DEVELOPMENT_S,
    BURST_START_S,
    CUSUM_THRESHOLD_M,
    DURATION_TOLERANCE_S,
    TRANSIENT_PERIOD_S,
    WAVE_SPEED_M_PER_S,
    event_and_sensor_names,
    file_sha256,
    separability_tensor,
    simulate_burst_block,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STATES = ROOT / "data/bwsn1/states.json"
DEFAULT_OUTPUT = ROOT / "output/bwsn1/signatures"


def _save_checkpoint(
    path: Path,
    detected: np.ndarray,
    amplitude: np.ndarray,
    duration: np.ndarray,
    completed: np.ndarray,
    events: list[str],
    sensors: list[str],
    states: list[dict],
) -> None:
    temporary = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(
        temporary,
        detected=detected,
        amplitude=amplitude,
        duration=duration,
        completed=completed,
        events=np.asarray(events),
        sensors=np.asarray(sensors),
        scenarios=np.asarray([state["name"] for state in states]),
        splits=np.asarray([state["split"] for state in states]),
    )
    temporary.replace(path)


def _load_or_initialize(
    checkpoint: Path,
    n_scenarios: int,
    n_events: int,
    n_sensors: int,
    events: list[str],
    sensors: list[str],
    states: list[dict],
) -> tuple[np.ndarray, ...]:
    shape = (n_scenarios, n_events, n_sensors)
    if not checkpoint.exists():
        return (
            np.zeros(shape, dtype=bool),
            np.zeros(shape, dtype=np.float32),
            np.zeros(shape, dtype=np.float32),
            np.zeros((n_scenarios, n_events), dtype=bool),
        )
    with np.load(checkpoint, allow_pickle=False) as retained:
        expected = {
            "events": events,
            "sensors": sensors,
            "scenarios": [state["name"] for state in states],
            "splits": [state["split"] for state in states],
        }
        for key, values in expected.items():
            if retained[key].astype(str).tolist() != values:
                raise ValueError(f"Checkpoint {key} do not match the requested library")
        return (
            retained["detected"].copy(),
            retained["amplitude"].copy(),
            retained["duration"].copy(),
            retained["completed"].copy(),
        )


def _full_observation_summary(
    states: list[dict], detected: np.ndarray, separability: np.ndarray
) -> pd.DataFrame:
    records = []
    for scenario, state in enumerate(states):
        event_detected = detected[scenario].any(axis=-1)
        pair_distinguished = separability[scenario].any(axis=-1)
        np.fill_diagonal(pair_distinguished, True)
        identifiable = pair_distinguished.all(axis=1)
        upper = np.triu_indices(pair_distinguished.shape[0], 1)
        records.append(
            {
                "scenario": state["name"],
                "split": state["split"],
                "detectable_events": int(event_detected.sum()),
                "identifiable_events": int(identifiable.sum()),
                "undetected_identifiable_events": int((~event_detected & identifiable).sum()),
                "distinguishable_event_pairs": int(pair_distinguished[upper].sum()),
                "total_event_pairs": int(len(upper[0])),
            }
        )
    return pd.DataFrame(records)


def run(args: argparse.Namespace) -> None:
    inp_file = Path(args.inp).resolve()
    state_file = Path(args.states).resolve()
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    with state_file.open(encoding="utf-8") as stream:
        state_payload = json.load(stream)
    if state_payload["network_sha256"] != file_sha256(inp_file):
        raise ValueError("Operating states were built from a different INP file")
    requested_splits = {value.strip() for value in args.splits.split(",")}
    states = [state for state in state_payload["states"] if state["split"] in requested_splits]
    events, sensors = event_and_sensor_names(inp_file)
    if args.event_limit:
        events = events[: args.event_limit]
    if args.scenario_limit:
        states = states[: args.scenario_limit]
    n_scenarios, n_events, n_sensors = len(states), len(events), len(sensors)
    checkpoint = output / "burst_features_checkpoint.npz"
    detected, amplitude, duration, completed = _load_or_initialize(
        checkpoint, n_scenarios, n_events, n_sensors, events, sensors, states
    )

    tasks = []
    for scenario_index, state in enumerate(states):
        missing = np.flatnonzero(~completed[scenario_index])
        for start in range(0, len(missing), args.block_size):
            indices = missing[start : start + args.block_size]
            tasks.append(
                (
                    str(inp_file),
                    scenario_index,
                    state,
                    indices.tolist(),
                    [events[index] for index in indices],
                    sensors,
                    args.suppress_transient_warnings,
                    args.burst_coefficient,
                )
            )
    print(
        f"Building {n_scenarios} scenarios x {n_events} fixed burst events at "
        f"{n_sensors} sensors with {args.workers} workers. "
        f"Remaining event blocks: {len(tasks)}",
        flush=True,
    )
    diagnostics = []
    started = time.perf_counter()
    if tasks:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = [executor.submit(simulate_burst_block, task) for task in tasks]
            for block_number, future in enumerate(as_completed(futures), start=1):
                (
                    scenario_index,
                    event_indices,
                    block_detected,
                    block_amplitude,
                    block_duration,
                    attempts,
                    warning_counts,
                    negative_pressure,
                    runtime,
                ) = future.result()
                detected[scenario_index, event_indices] = block_detected
                amplitude[scenario_index, event_indices] = block_amplitude
                duration[scenario_index, event_indices] = block_duration
                completed[scenario_index, event_indices] = True
                for local_index, event_index in enumerate(event_indices):
                    diagnostics.append(
                        {
                            "scenario": states[scenario_index]["name"],
                            "split": states[scenario_index]["split"],
                            "event": events[event_index],
                            "attempts": int(attempts[local_index]),
                            "warning_count": int(warning_counts[local_index]),
                            "negative_pressure_warning": bool(negative_pressure[local_index]),
                            "block_runtime_seconds": float(runtime),
                            "block_size": len(event_indices),
                        }
                    )
                if block_number % args.checkpoint_every == 0 or block_number == len(tasks):
                    _save_checkpoint(
                        checkpoint, detected, amplitude, duration, completed, events, sensors, states
                    )
                    finished = int(completed.sum())
                    print(
                        f"Completed {finished}/{completed.size} event simulations in "
                        f"{time.perf_counter() - started:.1f} s",
                        flush=True,
                    )

    if not completed.all():
        raise RuntimeError("Signature library is incomplete")
    final_path = output / "burst_features.npz"
    _save_checkpoint(final_path, detected, amplitude, duration, completed, events, sensors, states)
    separability = separability_tensor(detected, amplitude, duration)
    summary = _full_observation_summary(states, detected, separability)
    summary.to_csv(output / "full_observation_summary.csv", index=False)
    if diagnostics:
        pd.DataFrame(diagnostics).to_csv(output / "simulation_diagnostics.csv", index=False)
    metadata = {
        "identification_criterion": "distinguished_from_every_other_event",
        "network": str(inp_file),
        "network_sha256": file_sha256(inp_file),
        "operating_states": str(state_file),
        "n_scenarios": n_scenarios,
        "n_events": n_events,
        "n_sensors": n_sensors,
        "splits": sorted(requested_splits),
        "wave_speed_m_per_s": WAVE_SPEED_M_PER_S,
        "transient_period_s": TRANSIENT_PERIOD_S,
        "burst_start_s": BURST_START_S,
        "burst_development_s": BURST_DEVELOPMENT_S,
        "burst_coefficient": args.burst_coefficient,
        "cusum_threshold_m": CUSUM_THRESHOLD_M,
        "amplitude_tolerance_m": AMPLITUDE_TOLERANCE_M,
        "duration_tolerance_s": DURATION_TOLERANCE_S,
        "workers": args.workers,
        "block_size": args.block_size,
        "transient_warnings_suppressed": args.suppress_transient_warnings,
        "wall_runtime_seconds": time.perf_counter() - started,
    }
    with (output / "run_metadata.json").open("w", encoding="utf-8") as stream:
        json.dump(metadata, stream, indent=2)
    print(summary.groupby("split").agg(
        scenarios=("scenario", "count"),
        detectable_mean=("detectable_events", "mean"),
        identifiable_mean=("identifiable_events", "mean"),
        identifiable_min=("identifiable_events", "min"),
    ).to_string())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inp", default=str(ROOT / "data" / "bwsn1" / "Tnet3.inp"))
    parser.add_argument("--states", default=str(DEFAULT_STATES))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--splits", default="nominal,train,test")
    parser.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 1))
    parser.add_argument("--block-size", type=int, default=8)
    parser.add_argument("--checkpoint-every", type=int, default=10)
    parser.add_argument("--suppress-transient-warnings", action="store_true")
    parser.add_argument("--burst-coefficient", type=float, default=BURST_COEFFICIENT)
    parser.add_argument("--event-limit", type=int)
    parser.add_argument("--scenario-limit", type=int)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
