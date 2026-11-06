"""Build train and out-of-sample operating states for burst tests."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from wntcp.burst_scenarios import (
    file_sha256,
    generate_stratified_operating_states,
    nominal_operating_state,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INP = ROOT / "data" / "bwsn1" / "Tnet3.inp"
DEFAULT_OUTPUT = ROOT / "output/bwsn1/states"


def _parse_pump_status_configs(value: str) -> list[dict[str, int]]:
    if not value.strip():
        return [{}]
    configs = []
    for encoded_config in value.split("|"):
        config = {}
        for encoded_status in encoded_config.split(","):
            name, status = encoded_status.split("=", maxsplit=1)
            config[name.strip()] = int(status)
        configs.append(config)
    return configs


def run(args: argparse.Namespace) -> None:
    inp_file = Path(args.inp).resolve()
    output = Path(args.output).resolve()
    scratch = ROOT / "output" / "_hydraulics" / f"{inp_file.stem.lower()}_eps_states"
    output.mkdir(parents=True, exist_ok=True)

    nominal = nominal_operating_state(inp_file, scratch)
    if not nominal["feasible"]:
        raise RuntimeError("The nominal operating state is infeasible")
    snapshot_times = [int(value) for value in args.snapshot_times.split(",")]
    global_multipliers = [float(value) for value in args.global_multipliers.split(",")]
    pump_status_configs = _parse_pump_status_configs(args.pump_status_configs)
    train = generate_stratified_operating_states(
        inp_file,
        split="train",
        snapshot_times_s=snapshot_times,
        global_demand_multipliers=global_multipliers,
        seed=args.train_seed,
        scratch_root=scratch,
        spatial_sigma=args.spatial_sigma,
        correlation_length_fraction=args.correlation_length_fraction,
        replications=args.replications,
        initial_pump_status_configs=pump_status_configs,
    )
    test = generate_stratified_operating_states(
        inp_file,
        split="test",
        snapshot_times_s=snapshot_times,
        global_demand_multipliers=global_multipliers,
        seed=args.test_seed,
        scratch_root=scratch,
        spatial_sigma=args.spatial_sigma,
        correlation_length_fraction=args.correlation_length_fraction,
        replications=args.replications,
        initial_pump_status_configs=pump_status_configs,
    )
    states = [nominal, *train, *test]
    payload = {
        "network": str(inp_file),
        "network_sha256": file_sha256(inp_file),
        "state_generation": {
            "method": "stratified short-horizon EPS trajectories",
            "hydraulic_timestep_s": 1800,
            "snapshot_times_s": snapshot_times,
            "global_demand_multipliers": global_multipliers,
            "replications": args.replications,
            "initial_pump_status_configs": pump_status_configs,
            "minimum_pressure_m": 0.0,
            "minimum_tank_margin_m": 0.0,
            "hydraulic_bound_tolerance_m": 1e-4,
            "spatial_demand_log_sigma": args.spatial_sigma,
            "spatial_correlation_length_fraction": args.correlation_length_fraction,
            "train_seed": args.train_seed,
            "test_seed": args.test_seed,
        },
        "states": states,
    }
    with (output / "operating_states.json").open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2)

    records = []
    for state in states:
        record = {
            key: value
            for key, value in state.items()
            if key
            not in {
                "spatial_demand_factors",
                "junction_names",
                "junction_demands_m3s",
                "tank_levels_m",
                "pump_flow_m3s",
                "pump_status",
            }
        }
        record.update({f"tank_level_{key}_m": value for key, value in state["tank_levels_m"].items()})
        record.update({f"pump_flow_{key}_m3s": value for key, value in state["pump_flow_m3s"].items()})
        records.append(record)
    summary = pd.DataFrame(records)
    summary.to_csv(output / "operating_state_summary.csv", index=False)
    print(summary.groupby("split").agg(
        scenarios=("name", "count"),
        demand_min=("total_demand_m3s", "min"),
        demand_max=("total_demand_m3s", "max"),
        pressure_min=("minimum_pressure_m", "min"),
        tank_margin_min=("minimum_tank_margin_m", "min"),
        max_attempts=("generation_attempt", "max"),
    ).to_string())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inp", default=str(DEFAULT_INP))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--train-seed", type=int, default=20260720)
    parser.add_argument("--test-seed", type=int, default=20261720)
    parser.add_argument(
        "--snapshot-times",
        default="0,1800,3600,5400,7200,9000,10800,12600,14400",
    )
    parser.add_argument(
        "--global-multipliers",
        default="0.75,0.85,0.95,1.05,1.15,1.25",
    )
    parser.add_argument("--spatial-sigma", type=float, default=0.10)
    parser.add_argument("--correlation-length-fraction", type=float, default=0.20)
    parser.add_argument("--replications", type=int, default=1)
    parser.add_argument("--pump-status-configs", default="")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
