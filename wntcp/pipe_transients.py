"""Transient pressure histories and features for open pipes and fixed-head reservoirs.

The native solver consumes TSNet-initialized arrays in SI units. An event index
of -1 requests the no-burst baseline. Each row of the returned history corresponds
to the matching junction in the input's names array.
"""
import ctypes
import os
from pathlib import Path
import tempfile

import numpy as np


def prepare_input(inp, state, scratch, coefficient=0.002):
    """Build one operating state's immutable pipe and junction arrays."""
    from tsnet.network import topology
    from wntcp import burst_scenarios as bs

    work = Path.cwd()
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        try:
            m = bs._initialize_transient_model(
                str(inp), state, state["junction_names"], tmp
            )
        finally:
            os.chdir(work)
    names = list(m.junction_name_list)
    assert not (m.num_pumps or m.num_valves or m.num_tanks)
    assert list(state["junction_names"]) == names
    ns = len(names)
    pipes = list(m.pipes())
    dt = m.time_step
    lookup = {n: i for i, n in enumerate(names + list(m.reservoir_name_list))}
    adj1, adj2, _, _ = topology(m)
    offsets, nodes, neighbors, neighbor_offsets, props = [0], [], [], [0], []
    representative = [-1] * ns
    for j, (_, p) in enumerate(pipes):
        assert p.id == j + 1 and p.initial_status.name == "Open"
        offsets.append(offsets[-1] + len(p.initial_head))
        props.append(
            (
                9.8 / p.wavev,
                p.wavev / 9.8,
                np.pi * p.diameter**2 / 4.0,
                p.roughness * dt / 2.0 / p.diameter,
                p.theta,
            )
        )
        for end, (name, adj) in enumerate(
            ((p.start_node_name, adj1[j]), (p.end_node_name, adj2[j]))
        ):
            n = lookup[name]
            nodes.append(n)
            if n < ns:
                if representative[n] < 0:
                    representative[n] = 2 * j + end
                neighbors.extend(2 * (abs(i) - 1) + int(i > 0) for i in adj)
            neighbor_offsets.append(len(neighbors))
    assert min(representative) >= 0
    m.add_burst(names[0], bs.BURST_START_S, bs.BURST_DEVELOPMENT_S, coefficient)
    coeff = np.array([m.get_node(n).demand_coeff for n in names])
    elevation = np.array([m.get_node(n).elevation for n in names])
    snapshot_pressure = (
        np.array([m.get_node(n).initial_head for n in names]) - elevation
    )
    assert abs(snapshot_pressure.min() - state["minimum_pressure_m"]) < 0.02
    assert (coeff >= 0).all()
    return dict(
        offsets=np.int32(offsets),
        nodes=np.int32(nodes),
        neighbors=np.int32(neighbors),
        neighbor_offsets=np.int32(neighbor_offsets),
        representative=np.int32(representative),
        props=np.float64(props),
        elevation=elevation.astype(float),
        demand=coeff.astype(float),
        initial_h=np.concatenate([p.initial_head for _, p in pipes]),
        initial_v=np.concatenate([p.initial_velocity for _, p in pipes]),
        dt=dt,
        burst=m.get_node(names[0]).burst_coeff,
        names=np.array(names),
    )


def load_library(path):
    """Load the compiled pipe solver shared library."""
    library = ctypes.CDLL(str(path))
    ptr = ctypes.c_void_p
    number = ctypes.c_int
    library.histories.argtypes = (
        [number] * 3 + [ctypes.c_double, number] + [ptr] * 12
    )
    library.extract.argtypes = [
        number,
        number,
        ptr,
        ptr,
        ctypes.c_double,
        ctypes.c_double,
        ptr,
        ptr,
        ptr,
    ]
    return library


def simulate(library, d, event):
    n, t = len(d["names"]), len(d["burst"])
    h = np.empty((n, t))
    dt = float(d["dt"])
    args = [
        d[k].ctypes.data
        for k in (
            "offsets",
            "nodes",
            "neighbor_offsets",
            "neighbors",
            "representative",
            "props",
            "elevation",
            "demand",
            "burst",
            "initial_h",
            "initial_v",
        )
    ]
    issues = library.histories(len(d["props"]), n, t, dt, event, *args, h.ctypes.data)
    if issues < 0 or not np.isfinite(h).all():
        raise ValueError(f"Nonfinite head for burst index {event}")
    return h, np.arange(t) * dt, issues


def features(library, head, timestamp):
    n, t = head.shape
    det = np.zeros(n, np.uint8)
    amp = np.zeros(n, np.float32)
    dur = np.zeros(n, np.float32)
    args = [a.ctypes.data for a in (det, amp, dur)]
    code = library.extract(
        n,
        t,
        timestamp.ctypes.data,
        head.ctypes.data,
        5.0,
        0.5 - 2 * timestamp[1],
        *args,
    )
    if code:
        raise RuntimeError("CUSUM reverse scan failed")
    return det.astype(bool), amp, dur
