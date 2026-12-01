"""Compare single-sensor and pairwise distinctions in training and nominal states."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from wntcp.packed_distinctions import library_distinctions

ROOT = Path(__file__).resolve().parents[1]


def run(args):
    with np.load(args.library, allow_pickle=False) as data:
        detected = data["detected"]
        separability = library_distinctions(detected, data["amplitude"], data["duration"])
        names = data["scenarios"].astype(str)
        splits = data["splits"].astype(str)
    nominal = np.flatnonzero(splits == "nominal")
    if len(nominal) != 1:
        raise ValueError("One nominal state is required")
    upper = np.triu_indices(detected.shape[1], 1)
    nominal_pairs = separability[nominal[0]][upper]
    records = []
    for index in np.flatnonzero(splits == "train"):
        scenario = separability[index]
        changed = scenario[upper] != nominal_pairs
        identified = scenario.any(axis=-1).all(axis=1)
        records.append({"scenario": names[index],
                        "changed_pair_fraction": float(changed.any(axis=1).mean()),
                        "changed_indicator_fraction": float(changed.mean()),
                        "identifiable_events": int(identified.sum())})
    frame = pd.DataFrame(records)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output / "scenario_variability.csv", index=False)
    print(frame.select_dtypes(include="number").agg(["mean", "min", "max"]).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", default=str(ROOT / "data/bwsn1/train.npz"))
    parser.add_argument("--output", default=str(ROOT / "output/bwsn1/variability"))
    run(parser.parse_args())
