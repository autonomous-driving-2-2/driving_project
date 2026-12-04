"""Configuration: YAML files -> nested dataclasses.

Several YAML files can be layered (later ones override earlier ones key by key), e.g.
``default.yaml`` then ``provisional_test.yaml``. A value equal to the string
``UNRESOLVED`` marks a decision not taken with the user yet; reading it through
:func:`req` raises :class:`UnresolvedConfigError`, so nothing silently runs on an
invented default. :meth:`Config.unresolved` lists everything still open.
"""

from __future__ import annotations

import copy
import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

UNRESOLVED = "UNRESOLVED"
PROJECT_ROOT = Path(__file__).resolve().parents[1]


class UnresolvedConfigError(RuntimeError):
    """A config value that has not been agreed with the user was required."""


def req(value: Any, name: str) -> Any:
    """Return ``value`` or raise if it is still ``UNRESOLVED``."""
    if isinstance(value, str) and value == UNRESOLVED:
        raise UnresolvedConfigError(
            f"config '{name}' is UNRESOLVED — decide it with the user (or load an overlay "
            f"such as configs/provisional_test.yaml for testing)")
    if isinstance(value, dict):
        for k, v in value.items():
            req(v, f"{name}.{k}")
    return value


@dataclass
class Paths:
    race_stack: str = UNRESOLVED
    map_dir: str = UNRESOLVED
    map_name: str = UNRESOLVED
    sim_map_variant: str = ""
    waypoints_file: str = UNRESOLVED
    raceline_key: str = UNRESOLVED
    race_manager_params: str = UNRESOLVED
    run_dir: str = "runs"

    @property
    def waypoints_path(self) -> Path:
        return Path(self.map_dir) / self.waypoints_file

    @property
    def sim_map_stem(self) -> str:
        """Map path without extension as F110Env expects (``map=...``)."""
        return str(Path(self.map_dir) / f"{self.map_name}{self.sim_map_variant}")


@dataclass
class Sim:
    physics_dt: float = UNRESOLVED
    integrator: str = UNRESOLVED
    control_dt: float = UNRESOLVED
    num_beams: int = UNRESOLVED
    fov: float = UNRESOLVED
    lidar_offset: float = UNRESOLVED
    steer_delay_buffer: int = UNRESOLVED

    @property
    def substeps(self) -> int:
        n = req(self.control_dt, "sim.control_dt") / req(self.physics_dt, "sim.physics_dt")
        if abs(n - round(n)) > 1e-9:
            raise ValueError(f"control_dt/physics_dt must be an integer, got {n}")
        return int(round(n))


@dataclass
class Vehicle:
    mu: float = UNRESOLVED
    C_Sf: float = UNRESOLVED
    C_Sr: float = UNRESOLVED
    lf: float = UNRESOLVED
    lr: float = UNRESOLVED
    h: float = UNRESOLVED
    m: float = UNRESOLVED
    I: float = UNRESOLVED
    s_min: float = UNRESOLVED
    s_max: float = UNRESOLVED
    sv_min: float = UNRESOLVED
    sv_max: float = UNRESOLVED
    v_switch: float = UNRESOLVED
    a_max: float = UNRESOLVED
    v_min: float = UNRESOLVED
    v_max: float = UNRESOLVED
    width: float = UNRESOLVED
    length: float = UNRESOLVED
    kinematic_switch_speed: float = UNRESOLVED

    def gym_params(self) -> dict:
        """The ``params`` dict F110Env takes (without the switch speed, which Gym hard-codes)."""
        d = dataclasses.asdict(self)
        d.pop("kinematic_switch_speed")
        return {k: req(v, f"vehicle.{k}") for k, v in d.items()}


@dataclass
class Obstacles:
    size: float = UNRESOLVED
    count_train: int = UNRESOLVED
    count_eval: int = UNRESOLVED


@dataclass
class Action:
    a_min: float = UNRESOLVED
    a_max: float = UNRESOLVED
    ddelta_min: float = UNRESOLVED
    ddelta_max: float = UNRESOLVED

    def bounds(self) -> tuple[list[float], list[float]]:
        """``(low, high)`` in the order of the action vector ``[a, d_delta]``."""
        lo = [req(self.a_min, "action.a_min"), req(self.ddelta_min, "action.ddelta_min")]
        hi = [req(self.a_max, "action.a_max"), req(self.ddelta_max, "action.ddelta_max")]
        return lo, hi


@dataclass
class Adapter:
    speed_integration_base: str = UNRESOLVED
    speed_cmd_min: float = UNRESOLVED
    speed_cmd_max: float = UNRESOLVED


@dataclass
class LidarObs:
    beams: int = UNRESOLVED
    first_beam: int = UNRESOLVED
    last_beam: int = UNRESOLVED
    pool: str = UNRESOLVED
    max_range: float = UNRESOLVED
    source: str = "frozen"          # "frozen" (scan at x0, Q8) | "reprojected" (map ray cast + detected obstacle points)
    channels: list = field(default_factory=lambda: ["combined"])   # subset/order of combined|walls|obstacles
    norm_range: Any = None          # reprojected only: clip ranges at this many m and divide by it (None = max_range)


@dataclass
class ObstacleObs:
    detect_threshold: float = 0.12  # m from the nearest map wall for a scan point to count as obstacle
    max_points: int = 192


@dataclass
class ReferenceObs:
    num_points: int = UNRESOLVED
    spacing_m: float = UNRESOLVED
    fields: list = UNRESOLVED


@dataclass
class StateObs:
    fields: list = UNRESOLVED


@dataclass
class CommandHistoryObs:
    length: int = UNRESOLVED


@dataclass
class Observation:
    lidar: LidarObs = field(default_factory=LidarObs)
    reference: ReferenceObs = field(default_factory=ReferenceObs)
    state: StateObs = field(default_factory=StateObs)
    command_history: CommandHistoryObs = field(default_factory=CommandHistoryObs)
    obstacles: ObstacleObs = field(default_factory=ObstacleObs)
    normalization: Any = UNRESOLVED


@dataclass
class LidarEncoderCfg:
    channels: list = UNRESOLVED
    kernel_sizes: list = UNRESOLVED
    strides: list = UNRESOLVED
    feature_dim: int = UNRESOLVED


@dataclass
class MLPCfg:
    hidden_dim: int = UNRESOLVED
    num_layers: int = UNRESOLVED
    activation: str = UNRESOLVED


@dataclass
class PolicyCfg:
    lidar_encoder: LidarEncoderCfg = field(default_factory=LidarEncoderCfg)
    mlp: MLPCfg = field(default_factory=MLPCfg)
    distribution: str = UNRESOLVED
    std_min: float = UNRESOLVED
    std_max: float = UNRESOLVED


@dataclass
class StepMPPICfg:
    num_samples_train: int = UNRESOLVED
    num_samples_infer: int = UNRESOLVED
    temperature_init: float = UNRESOLVED
    clamp_samples: bool = False
    cost_features: list = UNRESOLVED
    cost_weight_init: Any = UNRESOLVED
    feature_scales: Any = UNRESOLVED
    clearance_source: str = UNRESOLVED
    car_radius: float = UNRESOLVED
    boundary_margin: float = UNRESOLVED
    obstacle_margin: float = 0.0    # footprint features (obstacle_fp_sq, wall_fp_sq)
    wall_margin: float = 0.0


@dataclass
class ModelCfg:
    actuator: str = "direct"        # "direct" | "gym_pid" (see dynamics/integrators.py)


@dataclass
class FootprintCfg:
    offsets: list = field(default_factory=lambda: [0.1875, 0.3525])   # circle centres ahead of the CoG, m
    radius: float = 0.176


@dataclass
class ControllerCfg:
    state_source: str = UNRESOLVED


@dataclass
class ObjectiveCfg:
    reference_mode: str = UNRESOLVED
    reference_speed_scale: float = UNRESOLVED
    Q: Any = UNRESOLVED
    R: Any = UNRESOLVED
    penalties: Any = UNRESOLVED
    entropy_coef: float = UNRESOLVED
    obstacle_margin: float = 0.0    # footprint penalties (penalties.obstacle_fp / wall_fp)
    wall_margin: float = 0.0
    obstacle_soft_margin: float = 0.0   # penalties.obstacle_soft: wide, weak footprint margin
    obstacle_lat_width: float = 0.47    # penalties.obstacle_lat: required |d_car - d_obs| (m)
    obstacle_lat_window: float = 0.6    # ... applied while |s_car - s_obs| < window (m), linear taper


@dataclass
class TrainCfg:
    horizon: int = UNRESOLVED
    batch_size: int = UNRESOLVED
    num_instances: int = UNRESOLVED
    iterations: int = UNRESOLVED
    optimizer: str = UNRESOLVED
    lr_policy: float = UNRESOLVED
    lr_cost: float = UNRESOLVED
    lr_temperature: float = UNRESOLVED
    weight_decay: float = UNRESOLVED
    grad_clip: float = UNRESOLVED
    init_perturbation: Any = UNRESOLVED
    log_every: int = 10
    checkpoint_every: int = UNRESOLVED
    eval_every: int = UNRESOLVED
    obstacle_ahead_prob: float = 0.0     # fraction of instances started with an obstacle ahead
    obstacle_ahead_range: list = field(default_factory=lambda: [1.0, 6.0])   # m of arc length before it
    instances_per_layout: int = 8
    lr_schedule: str = "constant"        # "constant" | "cosine"
    refresh_every: int = 0               # on-policy instance refresh period (0 = off), training/refresh.py
    refresh_fraction: float = 0.25
    refresh_stride: int = 4              # control steps between stored states
    refresh_episode_steps: int = 400
    refresh_samples: int = 128           # K of the controller used for collection
    ema_decay: float = 0.0               # >0: checkpoints/evals use an EMA (Polyak average) of the learned values
    compile: bool = False                # torch.compile the RK4 step (needs CXX with C++20, e.g. g++-11)


@dataclass
class EvalCfg:
    laps: int = UNRESOLVED
    seeds: list = UNRESOLVED
    max_lap_time: float = UNRESOLVED
    render: bool = False


@dataclass
class Config:
    seed: int = UNRESOLVED
    device: str = "cpu"
    paths: Paths = field(default_factory=Paths)
    sim: Sim = field(default_factory=Sim)
    vehicle: Vehicle = field(default_factory=Vehicle)
    obstacles: Obstacles = field(default_factory=Obstacles)
    action: Action = field(default_factory=Action)
    adapter: Adapter = field(default_factory=Adapter)
    observation: Observation = field(default_factory=Observation)
    policy: PolicyCfg = field(default_factory=PolicyCfg)
    step_mppi: StepMPPICfg = field(default_factory=StepMPPICfg)
    controller: ControllerCfg = field(default_factory=ControllerCfg)
    model: ModelCfg = field(default_factory=ModelCfg)
    footprint: FootprintCfg = field(default_factory=FootprintCfg)
    objective: ObjectiveCfg = field(default_factory=ObjectiveCfg)
    train: TrainCfg = field(default_factory=TrainCfg)
    eval: EvalCfg = field(default_factory=EvalCfg)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    def unresolved(self) -> list[str]:
        """Dotted names of every value still equal to ``UNRESOLVED``."""
        out: list[str] = []

        def walk(d: Any, prefix: str) -> None:
            if isinstance(d, dict):
                for k, v in d.items():
                    walk(v, f"{prefix}.{k}" if prefix else k)
            elif d == UNRESOLVED:
                out.append(prefix)

        walk(self.to_dict(), "")
        return out


def _deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _build(cls: type, data: dict, prefix: str) -> Any:
    """Instantiate dataclass ``cls`` from ``data``, rejecting unknown keys."""
    names = {f.name: f for f in dataclasses.fields(cls)}
    unknown = set(data) - set(names)
    if unknown:
        raise KeyError(f"unknown config keys under '{prefix or 'root'}': {sorted(unknown)}")
    kwargs = {}
    for name, f in names.items():
        if name not in data:
            continue
        v = data[name]
        ftype = f.default_factory if f.default_factory is not dataclasses.MISSING else None  # type: ignore[misc]
        if ftype is not None and dataclasses.is_dataclass(ftype) and isinstance(v, dict):
            kwargs[name] = _build(ftype, v, f"{prefix}.{name}" if prefix else name)
        else:
            kwargs[name] = v
    return cls(**kwargs)


def load_config(*paths: str | Path) -> Config:
    """Load and merge YAML files in order; relative paths resolve against the project root."""
    if not paths:
        paths = (PROJECT_ROOT / "configs" / "default.yaml",)
    merged: dict = {}
    for p in paths:
        p = Path(p)
        if not p.is_absolute() and not p.exists():
            p = PROJECT_ROOT / p
        with open(p) as f:
            merged = _deep_merge(merged, yaml.safe_load(f) or {})
    return _build(Config, merged, "")


def save_config(cfg: Config, path: str | Path) -> None:
    with open(path, "w") as f:
        yaml.safe_dump(cfg.to_dict(), f, sort_keys=False)
