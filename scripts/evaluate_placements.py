"""Evaluate retained burst-placement solutions on held-out scenarios."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from wntcp.burst_optimization import event_losses, full_observation_losses
from wntcp.packed_distinctions import PackedDistinctions, library_distinctions


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LIBRARY = ROOT / "data/bwsn1/test.npz"
DEFAULT_SOLUTIONS = ROOT / "results/bwsn1/solutions.json"


def run(args: argparse.Namespace) -> None:
    library = Path(args.library).resolve()
    solutions_file = Path(args.solutions).resolve()
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    with np.load(library, allow_pickle=False) as retained:
        detected = retained["detected"].copy()
        amplitude = retained["amplitude"].copy()
        duration = retained["duration"].copy()
        sensors = retained["sensors"].astype(str).tolist()
        scenarios = retained["scenarios"].astype(str).tolist()
        splits = retained["splits"].astype(str).tolist()
    if set(splits) != {"test"}:
        raise ValueError("The evaluation library must contain only held-out test scenarios")
    separability = library_distinctions(detected, amplitude, duration)
    floors = full_observation_losses(separability)
    with solutions_file.open(encoding="utf-8") as stream:
        payload = json.load(stream)
    if payload.get("identification_criterion") != "distinguished_from_every_other_event":
        raise ValueError("The layouts must be regenerated for the distinction-only model")

    sensor_lookup = {name: index for index, name in enumerate(sensors)}
    records = []
    summary = []
    for solution in payload["solutions"]:
        chosen = [sensor_lookup[name] for name in solution["chosen_sensors"]]
        losses = event_losses(separability, chosen)
        excess = losses - floors
        observed = detected[:, :, chosen].any(axis=-1)
        distinguished = (separability.distinguished(chosen) if isinstance(separability,PackedDistinctions)
                         else separability[:, :, :, chosen].any(axis=-1))
        diagonal = np.arange(detected.shape[1])
        distinguished[:, diagonal, diagonal] = True
        alternatives = (~distinguished).sum(axis=-1)
        undetected = (~observed).sum(axis=-1)
        undetected_ambiguous = (~observed & (alternatives > 0)).sum(axis=-1)
        undetected_identifiable = (~observed & (alternatives == 0)).sum(axis=-1)
        detected_ambiguous = (observed & (alternatives > 0)).sum(axis=-1)
        if not np.array_equal(losses, undetected_ambiguous + detected_ambiguous):
            raise AssertionError("Ambiguity decomposition does not match event loss")
        mean_alternatives = alternatives.mean(axis=-1)
        pair_count = detected.shape[1] * (detected.shape[1] - 1) // 2
        distinguished_pairs = pair_count - alternatives.sum(axis=-1) // 2
        for index, (scenario, loss, floor) in enumerate(zip(scenarios, losses, floors)):
            records.append(
                {
                    "model": solution["label"],
                    "scenario": scenario,
                    "loss": int(loss),
                    "full_observation_loss": int(floor),
                    "excess_loss": int(loss - floor),
                    "undetected_events": int(undetected[index]),
                    "undetected_ambiguous_events": int(undetected_ambiguous[index]),
                    "undetected_identifiable_events": int(undetected_identifiable[index]),
                    "detected_ambiguous_events": int(detected_ambiguous[index]),
                    "distinguished_pairs": int(distinguished_pairs[index]),
                    "mean_alternatives": float(mean_alternatives[index]),
                }
            )
        summary.append(
            {
                "model": solution["label"],
                "sensors": len(chosen),
                "mean_loss": float(losses.mean()),
                "maximum_loss": int(losses.max()),
                "mean_excess_over_full_observation": float(excess.mean()),
                "maximum_excess_over_full_observation": int(excess.max()),
                "mean_undetected_events": float(undetected.mean()),
                "mean_undetected_ambiguous_events": float(undetected_ambiguous.mean()),
                "mean_undetected_identifiable_events": float(undetected_identifiable.mean()),
                "mean_detected_ambiguous_events": float(detected_ambiguous.mean()),
                "mean_distinguished_pairs": float(distinguished_pairs.mean()),
                "mean_alternatives": float(mean_alternatives.mean()),
            }
        )
    pd.DataFrame(records).to_csv(output / "oos_scenario_losses.csv", index=False)
    summary_frame = pd.DataFrame(summary)
    summary_frame.to_csv(output / "oos_summary.csv", index=False)
    print(summary_frame.to_string(index=False))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", default=str(DEFAULT_LIBRARY))
    parser.add_argument("--solutions", default=str(DEFAULT_SOLUTIONS))
    parser.add_argument("--output", default=str(ROOT / "output/bwsn1/evaluation"))
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
