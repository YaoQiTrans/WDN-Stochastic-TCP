"""Exact placement models for transient burst-identification features."""

from __future__ import annotations

import math
import time

import gurobipy as gp
import numpy as np
from gurobipy import GRB

from .loss_aggregation import AggregatedLoss, _minimal_sets
from .packed_distinctions import PackedDistinctions

DEFAULT_SOLVER_OPTIONS = {"Threads": 4, "Seed": 0, "MIPGap": 0.0}


def _validate_separability(separability: np.ndarray) -> np.ndarray:
    if isinstance(separability, PackedDistinctions):
        return separability
    separability = np.asarray(separability, dtype=bool)
    if (separability.ndim != 4 or min(separability.shape) < 1
            or separability.shape[1] != separability.shape[2]):
        raise ValueError("separability must have shape (scenarios, events, events, sensors)")
    return separability


def event_losses(separability: np.ndarray, chosen: list[int]) -> np.ndarray:
    """Count events indistinguishable from at least one other candidate.

    Identification is conditional on a burst having occurred. Detection flags
    inform separability but are not an additional identification requirement.
    """
    separability = _validate_separability(separability)
    if isinstance(separability, PackedDistinctions):
        return (~separability.distinguished(chosen)).any(axis=-1).sum(axis=1,dtype=np.int32)
    n_scenarios, n_events = separability.shape[:2]
    losses = np.empty(n_scenarios, dtype=np.int32)
    for scenario in range(n_scenarios):
        if chosen:
            distinguished = separability[scenario, :, :, chosen].any(axis=0)
        else:
            distinguished = np.eye(n_events, dtype=bool)
        np.fill_diagonal(distinguished, True)
        losses[scenario] = int(np.any(~distinguished, axis=1).sum())
    return losses


def full_observation_losses(separability: np.ndarray) -> np.ndarray:
    separability = _validate_separability(separability)
    return event_losses(separability, list(range(separability.shape[-1])))


class NoIncumbent(RuntimeError):
    def __init__(self, model, method):
        self.status = int(model.Status)
        bound = float(model.ObjBound)
        self.bound = bound if abs(bound) < GRB.INFINITY else None
        super().__init__(f"No feasible solution returned for {method} (status {self.status})")


def _solution(model, x, n_sensors, method, extra=None) -> dict:
    if model.SolCount == 0:
        raise NoIncumbent(model, method)
    result = {
        "method": method,
        "identification_criterion": "distinguished_from_every_other_event",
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


def _build_full_model(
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


def solve_l_shaped(
    separability: np.ndarray,
    budget: int,
    time_limit: float = 3600.0,
    warm_start: list[int] | None = None,
    solver_options: dict | None = None,
    probabilities: np.ndarray | None = None,
) -> dict:
    """Solve the weighted event-loss model by group optimality cuts."""
    started = time.perf_counter()
    separability = _validate_separability(separability)
    n_scenarios, _, _, n_sensors = separability.shape
    if not 0 <= budget <= n_sensors:
        raise ValueError("budget must lie between zero and the candidate count")
    if probabilities is None:
        probabilities = np.full(n_scenarios, 1.0 / n_scenarios)
    probabilities = np.asarray(probabilities, dtype=float)
    if (probabilities.shape != (n_scenarios,) or not np.all(probabilities > 0)
            or not np.isclose(probabilities.sum(), 1.0, rtol=0, atol=1e-10)):
        raise ValueError("scenario probabilities must be positive and sum to one")

    loss = AggregatedLoss(separability, probabilities)
    options = {**DEFAULT_SOLVER_OPTIONS, **(solver_options or {})}
    with gp.Model("group_l_shaped") as model:
        model.Params.OutputFlag = 0
        model.Params.TimeLimit = time_limit
        for parameter, value in options.items():
            model.setParam(parameter, value)
        model.Params.LazyConstraints = 1
        x = list(model.addVars(n_sensors, vtype=GRB.BINARY, name="x").values())
        theta = [model.addVar(ub=w, name=f"theta[{g}]")
                 for g, w in enumerate(loss.group_weights)]
        model.addConstr(gp.quicksum(x) <= budget)
        model.setObjective(loss.fixed_loss + gp.quicksum(theta), GRB.MINIMIZE)
        for group, anchors in enumerate(loss.anchors):
            for anchor in anchors:
                coverage = gp.quicksum(x[i] for i in loss.sensors[anchor])
                model.addConstr(theta[group] >= loss.group_weights[group] * (1 - coverage))
        if warm_start is not None:
            initial = np.zeros(n_sensors)
            initial[warm_start] = 1
            for variable, value in zip(x, initial):
                variable.Start = value
            for variable, value in zip(theta, loss.evaluate(initial)[0]):
                variable.Start = value

        statistics = dict(root_relaxations=0, incumbents_checked=0, root_cuts=0, integer_cuts=0)
        def separate(cb, where):
            if where == GRB.Callback.MIPSOL:
                statistics["incumbents_checked"] += 1
                get_values = cb.cbGetSolution
                counter = "integer_cuts"
            elif where == GRB.Callback.MIPNODE:
                if (statistics["root_relaxations"] >= 10 or cb.cbGet(GRB.Callback.MIPNODE_NODCNT) != 0
                        or cb.cbGet(GRB.Callback.MIPNODE_STATUS) != GRB.OPTIMAL):
                    return
                statistics["root_relaxations"] += 1
                get_values = cb.cbGetNodeRel
                counter = "root_cuts"
            else:
                return
            values, active, witnesses = loss.evaluate(np.asarray(get_values(x)))
            for group in np.flatnonzero(values - np.asarray(get_values(theta)) > 1e-7):
                intercept, coefficients = loss.cut(group, active, witnesses)
                indices = np.flatnonzero(coefficients)
                coverage = gp.LinExpr(coefficients[indices], [x[i] for i in indices])
                cb.cbLazy(theta[group] + coverage >= intercept)
                statistics[counter] += 1

        callback_errors = []
        def guarded_separation(cb, where):
            try:
                separate(cb, where)
            except Exception as error:
                callback_errors.append(error)
                cb.terminate()

        build_runtime = time.perf_counter() - started
        if theta:
            model.optimize(guarded_separation)
        else:
            model.optimize()
        if callback_errors:
            raise callback_errors[0]
        return _solution(model, x, n_sensors, "l_shaped", {
            "solver_options": options, **loss.statistics, **statistics,
            "build_runtime": build_runtime, "wall_runtime": time.perf_counter() - started,
        })


def solve_full_formulation(
    separability: np.ndarray,
    budget: int,
    time_limit: float = 3600.0,
    solver_options: dict | None = None,
) -> dict:
    """Solve the complete deterministic equivalent for benchmarking."""
    started = time.time()
    separability = _validate_separability(separability)
    n_scenarios, n_events, _, n_sensors = separability.shape
    model, x, z = _build_full_model(
        n_scenarios,
        n_events,
        n_sensors,
        budget,
        time_limit,
    )
    try:
        model.Params.LazyConstraints = 0
        options = {**DEFAULT_SOLVER_OPTIONS, **(solver_options or {})}
        for parameter, value in options.items():
            model.setParam(parameter, value)
        pair_rows = 0
        if isinstance(separability, PackedDistinctions):
            from scipy.sparse import csr_matrix, hstack
            left, right = np.triu_indices(n_events,1)
            for scenario in range(n_scenarios):
                variables = list(x.values()) + [z[scenario,e] for e in range(n_events)]
                indicators = separability[scenario]
                for start in range(0,len(left),2048):
                    a,b = left[start:start+2048],right[start:start+2048]
                    rows = 2*len(a)
                    covers = csr_matrix(indicators[a,b])
                    losses = csr_matrix((np.ones(rows),(np.arange(rows),np.column_stack((a,b)).ravel())),
                                        shape=(rows,n_events))
                    matrix = hstack([covers[np.repeat(np.arange(len(a)),2)],losses],format="csr")
                    model.addMConstr(matrix,variables,">",np.ones(rows))
                    pair_rows += rows
                model.update()
        else:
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
                "solver_options": options,
                "pair_rows": pair_rows,
                "build_runtime": build_runtime,
                "wall_runtime": time.time() - started,
            },
        )
        return result
    finally:
        model.dispose()


def solve_nominal_saturation_budget(
    separability: np.ndarray,
    time_limit: float = 3600.0,
    solver_options: dict | None = None,
) -> dict:
    """Find the smallest layout attaining nominal full-observation performance."""
    separability = _validate_separability(separability)
    if separability.shape[0] != 1:
        raise ValueError("The saturation budget must be based on one nominal scenario")
    _, n_events, _, n_sensors = separability.shape
    full_distinguished = separability[0].any(axis=-1)
    np.fill_diagonal(full_distinguished, True)
    identifiable = full_distinguished.all(axis=1)
    model = gp.Model("burst_nominal_saturation_budget")
    model.Params.OutputFlag = 0
    model.Params.TimeLimit = time_limit
    options = {**DEFAULT_SOLVER_OPTIONS, **(solver_options or {})}
    for parameter, value in options.items():
        model.setParam(parameter, value)
    x = model.addVars(n_sensors, vtype=GRB.BINARY, name="x")
    model.setObjective(gp.quicksum(x.values()), GRB.MINIMIZE)
    row_count = 0
    if isinstance(separability, PackedDistinctions):
        # A nominally identifiable endpoint requires its pair's distinguishing set
        # to be met. A constraint for a subset also satisfies every superset.
        first, second = np.triu_indices(n_events, 1)
        required = identifiable[first] | identifiable[second]
        masks = {int.from_bytes(raw, "little") for raw in
                 separability.bits[0, first[required], second[required]]}
        for mask in _minimal_sets(masks):
            cover = [x[i] for i in range(n_sensors) if mask & (1 << i)]
            model.addConstr(gp.quicksum(cover) >= 1)
            row_count += 1
    else:
        for event in np.flatnonzero(identifiable):
            for counterpart in range(n_events):
                if counterpart == event:
                    continue
                cover = np.flatnonzero(separability[0, event, counterpart])
                model.addConstr(gp.quicksum(x[int(sensor)] for sensor in cover) >= 1)
                row_count += 1
    model.optimize()
    result = _solution(
        model, x, n_sensors, "burst_nominal_saturation_budget",
        {"full_observation_identifiable_events": int(identifiable.sum()),
         "full_observation_loss": int(n_events - identifiable.sum()),
         "row_count": row_count, "solver_options": options},
    )
    model.dispose()
    return result
