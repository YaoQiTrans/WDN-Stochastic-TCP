"""Operating-state and transient-signature utilities for burst experiments."""

from __future__ import annotations

import contextlib
import copy
import hashlib
import io
import os
import shutil
import tempfile
import time
import uuid
import warnings
from pathlib import Path
from unittest.mock import patch

import numpy as np
import tsnet
import wntr
from tsnet.postprocessing.detect_cusum import detect_cusum
from tsnet.simulation import single
from tsnet.simulation import main as tsnet_moc
from tsnet.network import topology as tsnet_topology
from tsnet.simulation.solver import cal_friction, dead_end


WAVE_SPEED_M_PER_S = 1200.0
TRANSIENT_PERIOD_S = 8.0
BURST_START_S = 0.5
BURST_DEVELOPMENT_S = 1.0
BURST_COEFFICIENT = 0.002
CUSUM_THRESHOLD_M = 5.0
AMPLITUDE_TOLERANCE_M = 3.5
DURATION_TOLERANCE_S = 1.0
HYDRAULIC_BOUND_TOLERANCE_M = 1e-4


@contextlib.contextmanager
def _epanet_run():
    """Keep concurrent Windows EPANET calls from sharing native temporary files."""
    if os.name != "nt":
        yield
        return
    import msvcrt

    with (Path(tempfile.gettempdir()) / "wntcp_epanet.lock").open("a+b") as lock:
        lock.seek(0)
        while True:
            try:
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                break
            except PermissionError:
                time.sleep(0.025)
        try:
            yield
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def event_and_sensor_names(inp_file: Path) -> tuple[list[str], list[str]]:
    """Return the fixed burst-event set and candidate pressure-sensor set."""
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        model = tsnet.network.TransientModel(str(inp_file))
    excluded = set()
    for _, link in list(model.pumps()) + list(model.valves()):
        excluded.add(link.start_node_name)
        excluded.add(link.end_node_name)
    events = [name for name in model.junction_name_list if name not in excluded]
    return events, list(model.junction_name_list)


def _base_demands(model, junction_names: list[str]) -> np.ndarray:
    return np.asarray(
        [
            sum(series.base_value for series in model.get_node(name).demand_timeseries_list)
            for name in junction_names
        ],
        dtype=float,
    )


def spatial_correlation_factor(
    model,
    rng: np.random.Generator,
    spatial_sigma: float,
    correlation_length_fraction: float,
) -> np.ndarray:
    """Draw a smooth lognormal demand field over junction coordinates."""
    names = list(model.junction_name_list)
    coordinates = np.asarray([model.get_node(name).coordinates for name in names])
    distances = np.linalg.norm(
        coordinates[:, np.newaxis, :] - coordinates[np.newaxis, :, :], axis=2
    )
    diameter = float(distances.max())
    length = max(correlation_length_fraction * diameter, 1.0)
    covariance = np.exp(-distances / length)
    field = np.linalg.cholesky(covariance + 1e-8 * np.eye(len(names))) @ rng.normal(
        size=len(names)
    )
    factors = np.exp(spatial_sigma * field - 0.5 * spatial_sigma**2)
    demands = _base_demands(model, names)
    positive = demands > 0.0
    if positive.any():
        factors /= np.average(factors[positive], weights=demands[positive])
    return factors


def _set_base_demand_factors(
    model, junction_names: list[str], factors: np.ndarray
) -> None:
    for name, factor in zip(junction_names, factors):
        node = model.get_node(name)
        for series in node.demand_timeseries_list:
            if series.base_value > 0:
                series.base_value *= float(factor)


def simulate_eps_snapshot(
    inp_file: Path,
    scenario_name: str,
    split: str,
    snapshot_time_s: int,
    global_demand_multiplier: float,
    spatial_factors: np.ndarray,
    scratch_root: Path,
    initial_pump_statuses: dict[str, int] | None = None,
) -> dict:
    """Run a short EPS trajectory and return its final feasible state."""
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        model = wntr.network.WaterNetworkModel(str(inp_file))
    requested_pump_statuses = initial_pump_statuses or {}
    for name, status in requested_pump_statuses.items():
        model.get_link(name).initial_status = wntr.network.LinkStatus(int(status))
    junctions = list(model.junction_name_list)
    if len(spatial_factors) != len(junctions):
        raise ValueError("The spatial demand vector does not match the network")
    factors = float(global_demand_multiplier) * np.asarray(spatial_factors)
    _set_base_demand_factors(model, junctions, factors)
    model.options.time.duration = int(snapshot_time_s)
    model.options.time.hydraulic_timestep = 1800
    model.options.time.report_timestep = 1800
    model.options.time.pattern_timestep = 1800

    scratch_root.mkdir(parents=True, exist_ok=True)
    network_slug = Path(inp_file).stem.lower()
    scratch = scratch_root / f"{network_slug}_eps_{uuid.uuid4().hex}"
    scratch.mkdir(parents=False, exist_ok=False)
    try:
        with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
            warnings.simplefilter("ignore")
            with _epanet_run():
                results = wntr.sim.EpanetSimulator(model).run_sim(
                    file_prefix=str(scratch / "state")
                )
        timestamp = int(results.node["demand"].index[-1])
        demand = results.node["demand"].loc[timestamp, junctions].to_numpy(dtype=float)
        pressure = results.node["pressure"].loc[timestamp, junctions].to_numpy(dtype=float)
        tank_heads = results.node["head"].loc[timestamp, model.tank_name_list]
        tank_levels = {
            name: float(tank_heads[name] - model.get_node(name).elevation)
            for name in model.tank_name_list
        }
        pump_flow = results.link["flowrate"].loc[timestamp, model.pump_name_list]
        pump_status = results.link["status"].loc[timestamp, model.pump_name_list]
    finally:
        shutil.rmtree(scratch, ignore_errors=True)

    tank_margins = {}
    for name in model.tank_name_list:
        tank = model.get_node(name)
        level = tank_levels[name]
        tank_margins[name] = min(level - tank.min_level, tank.max_level - level)
    values = np.concatenate([demand, pressure, np.asarray(list(tank_levels.values()))])
    feasible = bool(
        np.isfinite(values).all()
        and pressure.min() >= 0.0
        and min(tank_margins.values(), default=np.inf)
        >= -HYDRAULIC_BOUND_TOLERANCE_M
        and np.isfinite(pump_status.to_numpy(dtype=float)).all()
    )
    return {
        "name": scenario_name,
        "split": split,
        "snapshot_time_s": timestamp,
        "global_demand_multiplier": float(global_demand_multiplier),
        "spatial_demand_factors": np.asarray(spatial_factors, dtype=float).tolist(),
        "junction_names": junctions,
        "junction_demands_m3s": demand.tolist(),
        "tank_levels_m": tank_levels,
        "pump_flow_m3s": {name: float(pump_flow[name]) for name in model.pump_name_list},
        "pump_status": {name: int(round(float(pump_status[name]))) for name in model.pump_name_list},
        "requested_pump_status": {
            name: int(status) for name, status in requested_pump_statuses.items()
        },
        "total_demand_m3s": float(demand.clip(min=0).sum()),
        "minimum_pressure_m": float(pressure.min()),
        "pressure_p05_m": float(np.quantile(pressure, 0.05)),
        "maximum_pressure_m": float(pressure.max()),
        "minimum_tank_margin_m": min(tank_margins.values(), default=None),
        "feasible": feasible,
    }




def generate_stratified_operating_states(
    inp_file: Path,
    split: str,
    snapshot_times_s: list[int],
    global_demand_multipliers: list[float],
    seed: int,
    scratch_root: Path,
    spatial_sigma: float = 0.10,
    correlation_length_fraction: float = 0.20,
    maximum_attempts_per_state: int = 100,
    replications: int = 1,
    initial_pump_status_configs: list[dict[str, int]] | None = None,
    minimum_pressure_m: float = 0.0,
) -> list[dict]:
    """Generate a balanced time-demand grid with independent spatial fields."""
    rng = np.random.default_rng(seed)
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        template = wntr.network.WaterNetworkModel(str(inp_file))
    pump_configs = initial_pump_status_configs or [{}]
    combinations = [
        (int(snapshot), float(multiplier), replication, pump_config)
        for snapshot in snapshot_times_s
        for multiplier in global_demand_multipliers
        for pump_config in pump_configs
        for replication in range(replications)
    ]
    states = []
    for index, (
        snapshot_time_s,
        global_multiplier,
        replication,
        pump_config,
    ) in enumerate(combinations):
        for attempt in range(1, maximum_attempts_per_state + 1):
            spatial = spatial_correlation_factor(
                template,
                rng,
                spatial_sigma=spatial_sigma,
                correlation_length_fraction=correlation_length_fraction,
            )
            state = simulate_eps_snapshot(
                inp_file=inp_file,
                scenario_name=f"{split}_{index:03d}",
                split=split,
                snapshot_time_s=snapshot_time_s,
                global_demand_multiplier=global_multiplier,
                spatial_factors=spatial,
                scratch_root=scratch_root,
                initial_pump_statuses=pump_config,
            )
            state["generation_attempt"] = attempt
            state["seed"] = seed
            state["replication"] = replication
            if state["feasible"] and state["minimum_pressure_m"] >= minimum_pressure_m:
                states.append(state)
                break
        else:
            raise RuntimeError(
                f"Could not generate feasible state {index} in split {split}"
            )
    return states


def nominal_operating_state(inp_file: Path, scratch_root: Path) -> dict:
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        model = wntr.network.WaterNetworkModel(str(inp_file))
    return simulate_eps_snapshot(
        inp_file=inp_file,
        scenario_name="nominal",
        split="nominal",
        snapshot_time_s=0,
        global_demand_multiplier=1.0,
        spatial_factors=np.ones(len(model.junction_name_list)),
        scratch_root=scratch_root,
    )


def apply_operating_state(model, state: dict, sensor_names: list[str]) -> None:
    if state["junction_names"] != sensor_names:
        raise ValueError("Operating-state junction order does not match the model")
    # Snapshot discharges already include EPANET's global demand multiplier.
    model.options.hydraulic.demand_multiplier = 1.0
    constant_pattern = "WNTCP-CONSTANT"
    if constant_pattern not in model.pattern_name_list:
        model.add_pattern(constant_pattern, [1.0])
    for name, demand in zip(sensor_names, state["junction_demands_m3s"]):
        series_list = model.get_node(name).demand_timeseries_list
        for index, series in enumerate(series_list):
            series.base_value = float(demand) if index == 0 else 0.0
            series.pattern_name = constant_pattern
    for name, level in state["tank_levels_m"].items():
        tank = model.get_node(name)
        tank.init_level = float(np.clip(level, tank.min_level, tank.max_level))
    for name, status in state["pump_status"].items():
        model.get_link(name).initial_status = wntr.network.LinkStatus(int(status))


def _extract_features(model, sensor_names: list[str]) -> tuple[np.ndarray, ...]:
    timestamps = np.asarray(model.simulation_timestamps, dtype=float)
    detected = np.zeros(len(sensor_names), dtype=bool)
    amplitude = np.zeros(len(sensor_names), dtype=np.float32)
    duration = np.zeros(len(sensor_names), dtype=np.float32)
    for sensor_index, sensor_name in enumerate(sensor_names):
        head = np.asarray(model.get_node(sensor_name)._head, dtype=float)
        starts, ends, changes = detect_cusum(
            timestamps,
            head,
            threshold=CUSUM_THRESHOLD_M,
            drift=0.0,
            show=False,
            ending=True,
        )
        valid = np.flatnonzero(timestamps[starts] >= BURST_START_S - 2.0 * model.time_step)
        if valid.size == 0:
            continue
        change_index = int(valid[0])
        detected[sensor_index] = True
        amplitude[sensor_index] = float(changes[change_index])
        duration[sensor_index] = float(
            timestamps[ends[change_index]] - timestamps[starts[change_index]]
        )
    return detected, amplitude, duration


def _initialize_transient_model(
    inp_file: str,
    state: dict,
    sensors: list[str],
    scratch: str,
):
    initialization_error = None
    for initialization_attempt in range(1, 4):
        initialization_directory = Path(scratch) / f"init_{initialization_attempt}"
        initialization_directory.mkdir()
        os.chdir(initialization_directory)
        try:
            with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
                warnings.simplefilter("ignore")
                candidate = tsnet.network.TransientModel(inp_file)
                apply_operating_state(candidate, state, sensors)
                candidate.set_wavespeed(WAVE_SPEED_M_PER_S)
                candidate.set_time(TRANSIENT_PERIOD_S)
                with _epanet_run():
                    return tsnet.simulation.Initializer(candidate, 0.0, "DD")
        except Exception as error:
            initialization_error = error
            time.sleep(0.5 * initialization_attempt)
    raise RuntimeError(
        f"Transient initialization failed for {state['name']} after three attempts"
    ) from initialization_error


def _fixed_head_topology(model):
    """Treat each pipe incident on a reservoir as a fixed-head boundary."""
    upstream, downstream, start_types, end_types = tsnet_topology(model)
    for _, pipe in model.pipes():
        for node, links, types in ((pipe.start_node, upstream, start_types),
                                   (pipe.end_node, downstream, end_types)):
            if node.node_type == "Reservoir":
                links[pipe.id - 1] = []
                types[pipe.id - 1] = ("Reservoir", node)
    return upstream, downstream, start_types, end_types


def _run_moc(model):
    if any(len(model.get_links_for_node(n)) > 1 for n in model.reservoir_name_list):
        with patch.object(tsnet_moc, "topology", _fixed_head_topology):
            return tsnet.simulation.MOCSimulator(model, "no")
    return tsnet.simulation.MOCSimulator(model, "no")


def _simulate_transient(model, state):
    """Keep prescribed terminal supplies at their pre-burst discharge."""
    supplies = {name: -demand for name, demand in
                zip(state["junction_names"], state["junction_demands_m3s"]) if demand < 0}
    if not supplies:
        return _run_moc(model)
    for name in supplies:
        links = model.get_links_for_node(name)
        if len(links) != 1 or model.get_link(links[0]).link_type != "Pipe":
            raise ValueError(f"Prescribed supply {name} must terminate a single pipe")

    def terminal(pipe, head, velocity, elevation, end, speed, gravity, friction_factor,
                 diameter, dt, roughness, friction, velocity_gradient, acceleration):
        node = pipe.start_node if end == 0 else pipe.end_node
        if node.name not in supplies:
            return dead_end(pipe, head, velocity, elevation, end, speed, gravity,
                            friction_factor, diameter, dt, roughness, friction,
                            velocity_gradient, acceleration)
        direction = 1 if end == 0 else -1
        drag = cal_friction(friction, friction_factor, diameter, velocity, roughness,
                            dt, acceleration, velocity_gradient, speed, gravity)
        inflow = supplies[node.name]
        # Incoming pipe characteristic at the prescribed supply before subtracting burst outflow.
        supply_head = (head + direction * speed / gravity *
                       (direction * inflow / pipe.area - velocity + drag)
                       + dt * velocity * pipe.theta)
        # With a burst at this same junction, h + b sqrt(h) = supply_head - elevation.
        pressure = supply_head - elevation
        if pressure > 0 and node.emitter_coeff > 0:
            coeff = speed * node.emitter_coeff / (gravity * pipe.area)
            root = 2 * pressure / (np.sqrt(coeff * coeff + 4 * pressure) + coeff)
            return elevation + root * root, direction * (inflow - node.emitter_coeff * root) / pipe.area
        return supply_head, direction * inflow / pipe.area

    # TSNet's standard junction boundary treats negative demand as pressure-dependent.
    with patch.object(single, "dead_end", terminal):
        result = _run_moc(model)
    for name, inflow in supplies.items():
        result.get_node(name).demand_discharge[:] = -inflow
    return result


def simulate_transient_baseline(task: tuple) -> tuple:
    """Simulate a no-event transient and report state stability metrics."""
    inp_file, scenario_index, state, sensors = task
    started = time.perf_counter()
    scratch = tempfile.mkdtemp(prefix="wntcp_tsnet_baseline_")
    previous_directory = os.getcwd()
    try:
        base_model = _initialize_transient_model(inp_file, state, sensors, scratch)
        with warnings.catch_warnings(record=True) as caught, contextlib.redirect_stdout(
            io.StringIO()
        ):
            warnings.simplefilter("default")
            model = _simulate_transient(base_model, state)
        heads = np.asarray(
            [np.asarray(model.get_node(name)._head, dtype=float) for name in sensors]
        )
        elevations = np.asarray(
            [float(model.get_node(name).elevation) for name in sensors]
        )[:, np.newaxis]
        maximum_head_drift = float(np.max(np.abs(heads - heads[:, [0]])))
        minimum_pressure = float(np.min(heads - elevations))
        negative_pressure = any(
            "Negative pressure" in str(item.message) for item in caught
        )
    finally:
        os.chdir(previous_directory)
        shutil.rmtree(scratch, ignore_errors=True)
    return (
        scenario_index,
        maximum_head_drift,
        minimum_pressure,
        len(caught),
        negative_pressure,
        time.perf_counter() - started,
    )


def simulate_burst_block(task: tuple) -> tuple:
    """Simulate one event block after initializing its operating state once."""
    (
        inp_file,
        scenario_index,
        state,
        event_indices,
        event_names,
        sensors,
        suppress_transient_warnings,
        burst_coefficient,
    ) = task
    started = time.perf_counter()
    scratch = tempfile.mkdtemp(prefix="wntcp_tsnet_")
    previous_directory = os.getcwd()
    try:
        base_model = _initialize_transient_model(inp_file, state, sensors, scratch)

        detected = np.zeros((len(event_names), len(sensors)), dtype=bool)
        amplitude = np.zeros((len(event_names), len(sensors)), dtype=np.float32)
        duration = np.zeros((len(event_names), len(sensors)), dtype=np.float32)
        attempts = np.zeros(len(event_names), dtype=np.int16)
        warning_counts = np.zeros(len(event_names), dtype=np.int16)
        negative_pressure = np.zeros(len(event_names), dtype=bool)
        for local_index, event_name in enumerate(event_names):
            last_error = None
            for attempt in range(1, 4):
                try:
                    model = copy.deepcopy(base_model)
                    with warnings.catch_warnings(record=True) as caught, contextlib.redirect_stdout(
                        io.StringIO()
                    ):
                        warnings.simplefilter(
                            "ignore" if suppress_transient_warnings else "default"
                        )
                        model.add_burst(
                            event_name,
                            BURST_START_S,
                            BURST_DEVELOPMENT_S,
                            burst_coefficient,
                        )
                        model = _simulate_transient(model, state)
                    detected[local_index], amplitude[local_index], duration[local_index] = (
                        _extract_features(model, sensors)
                    )
                    warning_counts[local_index] = len(caught)
                    negative_pressure[local_index] = any(
                        "Negative pressure" in str(item.message) for item in caught
                    )
                    attempts[local_index] = attempt
                    last_error = None
                    break
                except Exception as error:
                    last_error = error
                    time.sleep(0.5 * attempt)
            if last_error is not None:
                raise RuntimeError(
                    f"Transient simulation failed for {state['name']} and {event_name}"
                ) from last_error
    finally:
        os.chdir(previous_directory)
        shutil.rmtree(scratch, ignore_errors=True)
    return (
        scenario_index,
        np.asarray(event_indices, dtype=int),
        detected,
        amplitude,
        duration,
        attempts,
        warning_counts,
        negative_pressure,
        time.perf_counter() - started,
    )


def separability_tensor(
    detected: np.ndarray,
    amplitude: np.ndarray,
    duration: np.ndarray,
    amplitude_tolerance: float = AMPLITUDE_TOLERANCE_M,
    duration_tolerance: float = DURATION_TOLERANCE_S,
) -> np.ndarray:
    """Return scenario-event-pair-sensor separability indicators."""
    n_scenarios, n_events, n_sensors = detected.shape
    result = np.zeros((n_scenarios, n_events, n_events, n_sensors), dtype=bool)
    for scenario in range(n_scenarios):
        det = detected[scenario]
        both = det[:, np.newaxis, :] & det[np.newaxis, :, :]
        result[scenario] = (
            det[:, np.newaxis, :] != det[np.newaxis, :, :]
        ) | (
            both
            & (
                np.abs(
                    amplitude[scenario, :, np.newaxis, :]
                    - amplitude[scenario, np.newaxis, :, :]
                )
                > amplitude_tolerance
            )
        ) | (
            both
            & (
                np.abs(
                    duration[scenario, :, np.newaxis, :]
                    - duration[scenario, np.newaxis, :, :]
                )
                > duration_tolerance
            )
        )
        diagonal = np.arange(n_events)
        result[scenario, diagonal, diagonal, :] = True
    return result
