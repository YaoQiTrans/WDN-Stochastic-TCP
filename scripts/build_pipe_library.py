"""Generate reproducible, checkpointed pressure features for a pipe-only network."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
from wntcp import pipe_transients as moc


def hash_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def configure(inp, states, output, native, archive, coefficient):
    global INP, OUT, DLL, DATA, STATES, COEF, library
    INP, OUT, DLL, DATA, COEF = inp, output, native, archive, coefficient
    STATES = states
    library = moc.load_library(DLL)
    inputs.cache_clear()


@lru_cache(maxsize=1)
def inputs(s):
    with np.load(OUT / "inputs" / f"{s:03d}.npz", allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def prepare():
    payload = json.loads(STATES.read_text())
    if hash_file(INP) != payload["network_sha256"]:
        raise ValueError("Operating states belong to a different input network")
    folder = OUT / "inputs"
    folder.mkdir(parents=True, exist_ok=True)
    (OUT / "scratch").mkdir(exist_ok=True)
    for idx, state in enumerate(payload["states"]):
        arrays = moc.prepare_input(INP, state, OUT / "scratch", COEF)
        target = folder / f"{idx:03d}.npz"
        temp = target.with_suffix(".tmp.npz")
        np.savez(temp, **arrays)
        temp.replace(target)
    print(f"Prepared {len(payload['states'])} states", flush=True)


def simulate(s, e):
    return moc.simulate(library, inputs(s), e)


def features(head, timestamps):
    return moc.features(library, head, timestamps)


def block(task):
    s, first, last, path = task
    if path.exists():
        return last - first
    d = inputs(s)
    n = len(d["names"])
    flags = np.empty((last - first, n), bool)
    amplitude = np.empty((last - first, n), np.float32)
    duration = np.empty_like(amplitude)
    minima = np.empty(last - first)
    issues = np.empty(last - first, int)
    for i, e in enumerate(range(first, last)):
        h, t, issues[i] = simulate(s, e)
        minima[i] = np.min(h - d["elevation"][:, None])
        flags[i], amplitude[i], duration[i] = features(h, t)
    temp = path.with_suffix(f".{os.getpid()}.tmp.npz")
    np.savez_compressed(
        temp,
        detected=flags,
        amplitude=amplitude,
        duration=duration,
        minimum_pressure=minima,
        issues=issues,
        events=np.arange(first, last),
    )
    temp.replace(path)
    return last - first


def write_records(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def baseline(index):
    h, t, issues = simulate(index, -1)
    drift = float(np.max(np.abs(h - h[:, :1])))
    pressure = float(np.min(h - inputs(index)["elevation"][:, None]))
    if features(h, t)[0].any() or drift > 0.1 or pressure < 0 or issues:
        raise ValueError(
            f"Unstable no-burst state {index}, drift {drift}, minimum pressure {pressure}"
        )
    return drift, pressure


def run(args):
    states = json.loads(STATES.read_text())["states"]
    if hash_file(INP) != json.loads(STATES.read_text())["network_sha256"]:
        raise ValueError("Input network does not match operating states")
    generation = hashlib.sha256()
    for f in [DLL, STATES, Path(moc.__file__)] + sorted((OUT / "inputs").glob("*.npz")):
        generation.update(f.read_bytes())
    generation.update(str((COEF, args.block_size)).encode())
    checks = OUT / ("blocks_" + generation.hexdigest()[:12])
    checks.mkdir(exist_ok=True)
    n = len(inputs(0)["names"])
    tasks = [
        (s, start, min(start + args.block_size, n), checks / f"{s:03d}_{start:03d}.npz")
        for s in range(len(states))
        for start in range(0, n, args.block_size)
    ]
    if args.command == "simulate":
        missing = [task for task in tasks if not task[-1].exists()]
        started = time.perf_counter()
        with ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=configure,
            initargs=(INP, STATES, OUT, DLL, DATA, COEF),
        ) as pool:
            base = list(pool.map(baseline, range(len(states))))
            records = [
                dict(
                    scenario=s["name"],
                    split=s["split"],
                    maximum_head_drift_m=b[0],
                    minimum_pressure_m=b[1],
                )
                for s, b in zip(states, base)
            ]
            write_records(OUT / "baseline.csv", records)
            done = n * len(states) - sum(last - first for _, first, last, _ in missing)
            for i, count in enumerate(pool.map(block, missing), 1):
                done += count
                if i == 1 or i % 50 == 0 or i == len(missing):
                    print(
                        f"{done}/{n*len(states)} bursts; {time.perf_counter()-started:.1f}s",
                        flush=True,
                    )
        meta = dict(
            workers=args.workers,
            seconds=time.perf_counter() - started,
            blocks=len(missing),
            checkpoints=checks.name,
        )
        (OUT / "runtime.json").write_text(json.dumps(meta, indent=2))
        return
    with (OUT / "baseline.csv").open(newline="") as stream:
        baseline_rows = list(csv.DictReader(stream))
    assert [r["scenario"] for r in baseline_rows] == [s["name"] for s in states]
    dims = (len(states), n, n)
    sets = {
        k: np.empty(dims, tp)
        for k, tp in (
            ("detected", bool),
            ("amplitude", np.float32),
            ("duration", np.float32),
        )
    }
    diagnostics = []
    complete = np.zeros(dims[:2], bool)
    names = inputs(0)["names"]
    for s, first, last, path in tasks:
        with np.load(path) as z:
            np.testing.assert_array_equal(z["events"], np.arange(first, last))
            for k in sets:
                sets[k][s, first:last] = z[k]
            complete[s, first:last] = True
            minima, issues = z["minimum_pressure"], z["issues"]
            for i in range(last - first):
                diagnostics.append(
                    dict(
                        scenario=states[s]["name"],
                        split=states[s]["split"],
                        event=names[first + i],
                        minimum_pressure_m=minima[i],
                        invalid_characteristics=issues[i],
                    )
                )
    write_records(OUT / "burst_diagnostics.csv", diagnostics)
    assert (
        complete.all()
        and np.isfinite(sets["amplitude"]).all()
        and np.isfinite(sets["duration"]).all()
    )
    assert (sets["duration"] >= 0).all() and (sets["duration"] <= 8).all()
    assert not np.any(sets["amplitude"][~sets["detected"]]) and not np.any(
        sets["duration"][~sets["detected"]]
    )
    invalid = [
        r
        for r in diagnostics
        if r["invalid_characteristics"] or r["minimum_pressure_m"] < 0
    ]
    print(
        "Hydraulic exceptions",
        len(invalid),
        "minimum pressure",
        min(r["minimum_pressure_m"] for r in diagnostics),
        flush=True,
    )
    if invalid:
        raise ValueError("Hydraulic exceptions recorded in burst_diagnostics.csv")
    splits = np.array([s["split"] for s in states])
    labels = np.array([s["name"] for s in states])
    for label, mask in (("train", splits != "test"), ("test", splits == "test")):
        if not mask.any():
            continue
        target = DATA / f"{label}.npz"
        temp = target.with_suffix(".tmp.npz")
        np.savez_compressed(
            temp,
            events=names,
            sensors=names,
            scenarios=labels[mask],
            splits=splits[mask],
            completed=complete[mask],
            **{k: v[mask] for k, v in sets.items()},
        )
        temp.replace(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=("prepare", "simulate", "package")
    )
    parser.add_argument("--states", type=Path, default=Path("data/balerma/states.json"))
    parser.add_argument("--inp", type=Path, default=Path("data/balerma/Balerma.inp"))
    parser.add_argument("--output", type=Path, default=Path("output/balerma/features"))
    parser.add_argument("--native", required=True, type=Path)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--coefficient", type=float, default=0.002)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--block-size", type=int, default=8)
    args = parser.parse_args()
    archive = (args.archive or args.output / "library").resolve()
    configure(
        args.inp.resolve(),
        args.states.resolve(),
        args.output.resolve(),
        args.native.resolve(),
        archive,
        args.coefficient,
    )
    if args.command == "prepare":
        prepare()
    else:
        archive.mkdir(parents=True, exist_ok=True)
        run(args)
