"""Exact placement models for transient burst-identification features."""

from __future__ import annotations

import math
import time

import gurobipy as gp
import numpy as np
from gurobipy import GRB

from wntcp.burst_reduction import compile_cover_system, support_indices


INITIAL_HARD_COUNTERPARTS = 2


def _validate_features(
    detected: np.ndarray, separability: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    detected = np.asarray(detected, dtype=bool)
    separability = np.asarray(separability, dtype=bool)
    if detected.ndim != 3:
        raise ValueError("detected must have shape (scenarios, events, sensors)")
    expected = (
        detected.shape[0],
        detected.shape[1],
        detected.shape[1],
        detected.shape[2],
    )
    if separability.shape != expected:
        raise ValueError(f"separability must have shape {expected}")
    return detected, separability


def event_losses(
    detected: np.ndarray, separability: np.ndarray, chosen: list[int]
) -> np.ndarray:
    """Count events that are not detected and uniquely distinguished."""
    detected, separability = _validate_features(detected, separability)
    n_scenarios, n_events = detected.shape[:2]
    losses = np.empty(n_scenarios, dtype=np.int32)
    for scenario in range(n_scenarios):
        if chosen:
            event_detected = detected[scenario, :, chosen].any(axis=0)
            distinguished = separability[scenario, :, :, chosen].any(axis=0)
        else:
            event_detected = np.zeros(n_events, dtype=bool)
            distinguished = np.eye(n_events, dtype=bool)
        unresolved = (~event_detected) | np.any(~distinguished, axis=1)
        losses[scenario] = int(unresolved.sum())
    return losses


def full_observation_losses(
    detected: np.ndarray, separability: np.ndarray
) -> np.ndarray:
    detected, _ = _validate_features(detected, separability)
    return event_losses(detected, separability, list(range(detected.shape[-1])))


def _solution(model, x, n_sensors, method, extra=None) -> dict:
    if model.SolCount == 0:
        raise RuntimeError(f"No feasible solution for {method}. Status {model.Status}")
    result = {
        "method": method,
        "objective": float(model.ObjVal),
        "objective_bound": None if math.isinf(model.ObjBound) else float(model.ObjBound),
        "runtime": float(model.Runtime),
        "mip_gap": None if math.isinf(model.MIPGap) else float(model.MIPGap),
        "node_count": float(model.NodeCount),
        "status": int(model.Status),
        "chosen_indices": [sensor for sensor in range(n_sensors) if x[sensor].X > 0.5],
    }
    if extra:
        result.update(extra)
    return result


def _add_cover_row(model, z, x, cover) -> None:
    if len(cover):
        model.addConstr(z + gp.quicksum(x[int(sensor)] for sensor in cover) >= 1)
    else:
        model.addConstr(z >= 1)


def _add_lazy_cover_row(model, z, x, cover) -> None:
    if len(cover):
        model.cbLazy(z + gp.quicksum(x[int(sensor)] for sensor in cover) >= 1)
    else:
        model.cbLazy(z >= 1)


def _build_master(
    n_scenarios: int,
    n_events: int,
    n_sensors: int,
    budget: int,
    time_limit: float,
):
    if not 0 <= budget <= n_sensors:
        raise ValueError("budget must lie between zero and the candidate count")
    model = gp.Model("burst_expected_event_master")
    model.Params.OutputFlag = 0
    model.Params.TimeLimit = time_limit
    model.Params.LazyConstraints = 1
    x = model.addVars(n_sensors, vtype=GRB.BINARY, name="x")
    z = model.addVars(n_scenarios, n_events, lb=0.0, ub=1.0, name="z")
    loss = model.addVars(n_scenarios, lb=0.0, name="loss")
    model.addConstr(gp.quicksum(x.values()) <= budget)
    for scenario in range(n_scenarios):
        model.addConstr(
            loss[scenario] == gp.quicksum(z[scenario, event] for event in range(n_events))
        )
    mean_loss = gp.quicksum(loss.values()) / n_scenarios
    model.setObjective(mean_loss, GRB.MINIMIZE)
    return model, x, z


def _add_detection_rows(model, z, x, detected: np.ndarray) -> int:
    count = 0
    for scenario in range(detected.shape[0]):
        for event in range(detected.shape[1]):
            cover = np.flatnonzero(detected[scenario, event])
            _add_cover_row(model, z[scenario, event], x, cover)
            count += 1
    return count


def _add_initial_pair_rows(model, z, x, separability: np.ndarray) -> set[tuple]:
    known = set()
    n_scenarios, n_events, _, n_sensors = separability.shape
    row_count = min(INITIAL_HARD_COUNTERPARTS, n_events - 1)
    for scenario in range(n_scenarios):
        for event in range(n_events):
            cover_counts = separability[scenario, event].sum(axis=1).astype(int)
            cover_counts[event] = n_sensors + 1
            for counterpart in np.argsort(cover_counts, kind="stable")[:row_count]:
                counterpart = int(counterpart)
                cover = np.flatnonzero(separability[scenario, event, counterpart])
                _add_cover_row(model, z[scenario, event], x, cover)
                known.add((scenario, event, counterpart))
    return known


def solve_branch_and_cut(
    detected: np.ndarray,
    separability: np.ndarray,
    budget: int,
    time_limit: float = 3600.0,
    warm_start: list[int] | None = None,
    solver_options: dict | None = None,
) -> dict:
    """Solve the event-level model by exact lazy row generation."""
    started = time.time()
    detected, separability = _validate_features(detected, separability)
    n_scenarios, n_events, n_sensors = detected.shape
    model, x, z = _build_master(
        n_scenarios,
        n_events,
        n_sensors,
        budget,
        time_limit,
    )
    for parameter, value in (solver_options or {}).items():
        model.setParam(parameter, value)
    if warm_start is not None:
        selected = set(warm_start)
        for sensor in range(n_sensors):
            x[sensor].Start = 1.0 if sensor in selected else 0.0
    detection_rows = _add_detection_rows(model, z, x, detected)
    known_rows = _add_initial_pair_rows(model, z, x, separability)
    initial_pair_rows = len(known_rows)
    initial_known_rows = frozenset(known_rows)
    statistics = {"lazy_cuts": 0, "incumbents_checked": 0}
    x_list = [x[sensor] for sensor in range(n_sensors)]
    z_keys = [(scenario, event) for scenario in range(n_scenarios) for event in range(n_events)]
    z_list = [z[key] for key in z_keys]

    def separate(cb_model, where):
        if where != GRB.Callback.MIPSOL:
            return
        statistics["incumbents_checked"] += 1
        chosen = [
            sensor
            for sensor, value in enumerate(cb_model.cbGetSolution(x_list))
            if value > 0.5
        ]
        z_values = np.asarray(cb_model.cbGetSolution(z_list)).reshape(n_scenarios, n_events)
        for scenario in range(n_scenarios):
            if chosen:
                distinguished = separability[scenario, :, :, chosen].any(axis=0)
            else:
                distinguished = np.eye(n_events, dtype=bool)
            for event in range(n_events):
                if z_values[scenario, event] >= 1.0 - 1e-6:
                    continue
                for counterpart in np.flatnonzero(~distinguished[event]):
                    counterpart = int(counterpart)
                    key = (scenario, event, counterpart)
                    if key in initial_known_rows:
                        continue
                    cover = np.flatnonzero(separability[scenario, event, counterpart])
                    _add_lazy_cover_row(cb_model, z[scenario, event], x, cover)
                    if key not in known_rows:
                        known_rows.add(key)
                        statistics["lazy_cuts"] += 1
                    break

    model.optimize(separate)
    result = _solution(
        model,
        x,
        n_sensors,
        "burst_expected_branch_and_cut",
        {
            "detection_rows": detection_rows,
            "initial_pair_rows": initial_pair_rows,
            "lazy_cuts": statistics["lazy_cuts"],
            "incumbents_checked": statistics["incumbents_checked"],
            "wall_runtime": time.time() - started,
        },
    )
    model.dispose()
    return result


def solve_full_formulation(
    detected: np.ndarray,
    separability: np.ndarray,
    budget: int,
    time_limit: float = 3600.0,
    solver_options: dict | None = None,
) -> dict:
    """Solve the complete deterministic equivalent for benchmarking."""
    started = time.time()
    detected, separability = _validate_features(detected, separability)
    n_scenarios, n_events, n_sensors = detected.shape
    model, x, z = _build_master(
        n_scenarios,
        n_events,
        n_sensors,
        budget,
        time_limit,
    )
    model.Params.LazyConstraints = 0
    for parameter, value in (solver_options or {}).items():
        model.setParam(parameter, value)
    detection_rows = _add_detection_rows(model, z, x, detected)
    pair_rows = 0
    for scenario in range(n_scenarios):
        for first in range(n_events):
            for second in range(first + 1, n_events):
                cover = np.flatnonzero(separability[scenario, first, second])
                _add_cover_row(model, z[scenario, first], x, cover)
                _add_cover_row(model, z[scenario, second], x, cover)
                pair_rows += 2
    build_runtime = time.time() - started
    model.optimize()
    result = _solution(
        model,
        x,
        n_sensors,
        "burst_expected_full_formulation",
        {
            "detection_rows": detection_rows,
            "pair_rows": pair_rows,
            "build_runtime": build_runtime,
            "wall_runtime": time.time() - started,
        },
    )
    model.dispose()
    return result


def solve_structure_reduced(
    detected: np.ndarray,
    separability: np.ndarray,
    budget: int,
    time_limit: float = 3600.0,
    warm_start: list[int] | None = None,
    solver_options: dict | None = None,
) -> dict:
    """Solve by structure-reduced constraint generation (SRCG).

    Preprocessing is included in wall_runtime, but not Gurobi's runtime.
    """
    started = time.perf_counter()
    detected, separability = _validate_features(detected, separability)
    system = compile_cover_system(detected, separability)
    n_scenarios, n_events, n_sensors = detected.shape
    model, x, z = _build_master(
        n_scenarios, n_events, n_sensors, budget, time_limit,
    )
    for parameter, value in (solver_options or {}).items():
        model.setParam(parameter, value)
    if warm_start is not None:
        selected = set(warm_start)
        for sensor in range(n_sensors):
            x[sensor].Start = float(sensor in selected)
    x_list = list(x.values())
    z_list = [z[scenario, event] for scenario in range(n_scenarios) for event in range(n_events)]
    remaining = []
    initial_rows = 0
    for index, family in enumerate(system.families):
        if family == (0,):
            z_list[index].LB = 1.0
            remaining.append(())
            continue
        count = min(INITIAL_HARD_COUNTERPARTS, len(family))
        for mask in family[:count]:
            _add_cover_row(model, z_list[index], x, support_indices(mask))
        initial_rows += count
        remaining.append(family[count:])
    build_runtime = time.perf_counter() - started - system.statistics["preprocess_runtime"]
    statistics = {"lazy_cuts": 0, "lazy_submissions": 0, "incumbents_checked": 0,
                  "separation_runtime": 0.0}
    submitted = set()

    def separate(cb_model, where):
        if where != GRB.Callback.MIPSOL:
            return
        tick = time.perf_counter()
        statistics["incumbents_checked"] += 1
        selected = sum(1 << sensor for sensor, value in enumerate(cb_model.cbGetSolution(x_list))
                       if value > 0.5)
        z_values = cb_model.cbGetSolution(z_list)
        for index, family in enumerate(remaining):
            if z_values[index] >= 1.0 - 1e-6:
                continue
            for mask in family:
                if not (mask & selected):
                    _add_lazy_cover_row(cb_model, z_list[index], x, support_indices(mask))
                    statistics["lazy_submissions"] += 1
                    submitted.add((index, mask))
                    # Re-submit previously generated rows if violated: callbacks
                    # need not respect lazy rows from earlier callback invocations.
                    break
        statistics["separation_runtime"] += time.perf_counter() - tick

    model.optimize(separate)
    statistics["lazy_cuts"] = len(submitted)
    result = _solution(
        model, x, n_sensors, "burst_expected_srcg",
        {**system.statistics, **statistics, "initial_cover_rows": initial_rows,
         "initial_rows_per_event": INITIAL_HARD_COUNTERPARTS,
         "build_runtime": build_runtime, "wall_runtime": time.perf_counter() - started},
    )
    model.dispose()
    return result


def solve_pair_mct(
    separability: np.ndarray,
    budget: int,
    time_limit: float = 3600.0,
) -> dict:
    """Maximize distinguished event pairs for the supplied scenarios."""
    separability = np.asarray(separability, dtype=bool)
    if separability.ndim != 4 or separability.shape[1] != separability.shape[2]:
        raise ValueError("separability must have shape (scenarios, events, events, sensors)")
    n_scenarios, n_events, _, n_sensors = separability.shape
    model = gp.Model("burst_pair_mct")
    model.Params.OutputFlag = 0
    model.Params.TimeLimit = time_limit
    x = model.addVars(n_sensors, vtype=GRB.BINARY, name="x")
    pairs = [(first, second) for first in range(n_events) for second in range(first + 1, n_events)]
    y = model.addVars(n_scenarios, len(pairs), lb=0.0, ub=1.0, name="y")
    model.addConstr(gp.quicksum(x.values()) <= budget)
    for scenario in range(n_scenarios):
        for pair_index, (first, second) in enumerate(pairs):
            cover = np.flatnonzero(separability[scenario, first, second])
            if len(cover):
                model.addConstr(
                    y[scenario, pair_index]
                    <= gp.quicksum(x[int(sensor)] for sensor in cover)
                )
            else:
                model.addConstr(y[scenario, pair_index] == 0)
    model.setObjective(gp.quicksum(y.values()) / n_scenarios, GRB.MAXIMIZE)
    model.optimize()
    return _solution(
        model,
        x,
        n_sensors,
        "burst_pair_mct",
        {"pair_count": len(pairs), "scenario_count": n_scenarios},
    )


def solve_nominal_saturation_budget(
    detected: np.ndarray,
    separability: np.ndarray,
    time_limit: float = 3600.0,
) -> dict:
    """Find the smallest layout attaining nominal full-observation performance."""
    detected, separability = _validate_features(detected, separability)
    if detected.shape[0] != 1:
        raise ValueError("The saturation budget must be based on one nominal scenario")
    n_events, n_sensors = detected.shape[1:]
    full_detection = detected[0].any(axis=-1)
    full_distinguished = separability[0].any(axis=-1)
    identifiable = full_detection & full_distinguished.all(axis=1)
    model = gp.Model("burst_nominal_saturation_budget")
    model.Params.OutputFlag = 0
    model.Params.TimeLimit = time_limit
    x = model.addVars(n_sensors, vtype=GRB.BINARY, name="x")
    model.setObjective(gp.quicksum(x.values()), GRB.MINIMIZE)
    row_count = 0
    for event in np.flatnonzero(identifiable):
        detection_cover = np.flatnonzero(detected[0, event])
        model.addConstr(gp.quicksum(x[int(sensor)] for sensor in detection_cover) >= 1)
        row_count += 1
        for counterpart in range(n_events):
            if counterpart == event:
                continue
            cover = np.flatnonzero(separability[0, event, counterpart])
            model.addConstr(gp.quicksum(x[int(sensor)] for sensor in cover) >= 1)
            row_count += 1
    model.optimize()
    return _solution(
        model,
        x,
        n_sensors,
        "burst_nominal_saturation_budget",
        {
            "full_observation_identifiable_events": int(identifiable.sum()),
            "full_observation_loss": int(n_events - identifiable.sum()),
            "row_count": row_count,
        },
    )
