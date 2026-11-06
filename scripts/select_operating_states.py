"""Select a balanced set of transient-stable operating states."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import pandas as pd


def run(args: argparse.Namespace) -> None:
    source_file = Path(args.states).resolve()
    stability_file = Path(args.stability).resolve()
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    with source_file.open(encoding="utf-8") as stream:
        payload = json.load(stream)
    stability = pd.read_csv(stability_file)
    stable_names = set(stability.loc[stability["stable"], "scenario"].astype(str))
    nominal = [state for state in payload["states"] if state["split"] == "nominal"]
    if len(nominal) != 1 or nominal[0]["name"] not in stable_names:
        raise ValueError("Exactly one stable nominal state is required")

    selected = [nominal[0]]
    strata_counts = []
    for split in ("train", "test"):
        strata = defaultdict(list)
        for state in payload["states"]:
            if state["split"] != split or state["name"] not in stable_names:
                continue
            key = (
                float(state["global_demand_multiplier"]),
                tuple(sorted(state.get("requested_pump_status", {}).items())),
            )
            strata[key].append(state)
        for key in sorted(strata):
            available = strata[key]
            if len(available) < args.per_stratum:
                raise RuntimeError(
                    f"Only {len(available)} stable {split} states are available for {key}"
                )
            retained = available[: args.per_stratum]
            selected.extend(retained)
            strata_counts.append(
                {
                    "split": split,
                    "global_demand_multiplier": key[0],
                    "pump_status": json.dumps(dict(key[1]), sort_keys=True),
                    "stable_candidates": len(available),
                    "selected": len(retained),
                }
            )

    retained_payload = dict(payload)
    retained_payload["states"] = selected
    retained_payload["state_admission"] = {
        "source_operating_states": str(source_file),
        "stability_results": str(stability_file),
        "per_stratum": args.per_stratum,
        "selection_rule": "first stable states in source order",
    }
    with (output / "operating_states.json").open("w", encoding="utf-8") as stream:
        json.dump(retained_payload, stream, indent=2)

    records = []
    for state in selected:
        records.append(
            {
                "scenario": state["name"],
                "split": state["split"],
                "global_demand_multiplier": state["global_demand_multiplier"],
                "replication": state.get("replication"),
                "total_demand_m3s": state["total_demand_m3s"],
                "minimum_pressure_m": state["minimum_pressure_m"],
                "pump_status": json.dumps(state["pump_status"], sort_keys=True),
            }
        )
    pd.DataFrame(records).to_csv(output / "operating_state_summary.csv", index=False)
    pd.DataFrame(strata_counts).to_csv(output / "admission_summary.csv", index=False)
    print(pd.DataFrame(records).groupby("split").agg(
        scenarios=("scenario", "count"),
        demand_min=("total_demand_m3s", "min"),
        demand_max=("total_demand_m3s", "max"),
        pressure_min=("minimum_pressure_m", "min"),
    ).to_string())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--states", required=True)
    parser.add_argument("--stability", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--per-stratum", type=int, default=9)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
