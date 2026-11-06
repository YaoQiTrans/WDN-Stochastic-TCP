"""Exact support reduction for event-specific burst identification rows.

Rows can dominate one another only when they have the same scenario-event
loss variable. No event is removed from another event's alternative catalog.
"""

from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np


def support_indices(mask: int) -> tuple[int, ...]:
    """Decode a Python integer bit set (also supports more than 64 sensors)."""
    indices = []
    while mask:
        bit = mask & -mask
        indices.append(bit.bit_length() - 1)
        mask ^= bit
    return tuple(indices)


@dataclass(frozen=True)
class CoverSystem:
    # Families use scenario-major, event-minor ordering. (0,) fixes z to one.
    families: tuple[tuple[int, ...], ...]
    n_scenarios: int
    n_events: int
    n_sensors: int
    statistics: dict


def compile_cover_system(
    detected: np.ndarray, separability: np.ndarray
) -> CoverSystem:
    """Compile inclusion-minimal cover sets for each event-loss variable.

    With x >= 0, z + x(S) >= 1 implies z + x(T) >= 1 whenever S is
    contained in T. This preserves the entire feasible region, including
    fractional placements.
    """
    started = time.perf_counter()
    detected = np.asarray(detected, dtype=bool)
    separability = np.asarray(separability, dtype=bool)
    if detected.ndim != 3 or min(detected.shape) < 1:
        raise ValueError("detected must have nonempty shape (scenarios, events, sensors)")
    n_scenarios, n_events, n_sensors = detected.shape
    if separability.shape != (n_scenarios, n_events, n_events, n_sensors):
        raise ValueError("separability must have shape (scenarios, events, events, sensors)")
    families = []
    duplicate_rows = 0
    dominated_rows = 0
    fixed_events = 0
    # Pack per scenario to avoid a second copy of the full distinction tensor.
    for scenario in range(n_scenarios):
        detection_bits = np.packbits(detected[scenario], axis=-1, bitorder="little")
        pair_bits = np.packbits(separability[scenario], axis=-1, bitorder="little")
        for event in range(n_events):
            detection = int.from_bytes(detection_bits[event].tobytes(), "little")
            pairs = [
                int.from_bytes(pair_bits[event, other].tobytes(), "little")
                for other in range(n_events) if other != event
            ]
            # bin().count is deliberate: the research environment is Python 3.9.
            unique = set([detection] + pairs)
            duplicate_rows += n_events - len(unique)
            retained = []
            for mask in sorted(unique, key=lambda value: (bin(value).count("1"), value)):
                if any((smaller & mask) == smaller for smaller in retained):
                    dominated_rows += 1
                else:
                    retained.append(mask)
            if retained == [0]:
                fixed_events += 1
            families.append(tuple(retained))
    retained_rows = sum(len(family) for family in families)
    return CoverSystem(
        tuple(families), n_scenarios, n_events, n_sensors,
        {
            "complete_cover_rows": n_scenarios * n_events * n_events,
            "retained_cover_rows": retained_rows,
            "duplicate_rows_removed": duplicate_rows,
            "dominated_rows_removed": dominated_rows,
            "fixed_loss_events": fixed_events,
            "active_cover_rows": retained_rows - fixed_events,
            "preprocess_runtime": time.perf_counter() - started,
        },
    )
