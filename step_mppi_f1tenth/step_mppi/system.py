"""Builds every component from a Config so training, evaluation and tests share one wiring."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from step_mppi.config import Config, req
from step_mppi.dynamics.integrators import ControlStepModel
from step_mppi.dynamics.single_track import VehicleParams
from step_mppi.env.action_adapter import ActionAdapter
from step_mppi.mppi.cost_features import SingleStepFeatures
from step_mppi.mppi.learned_params import StepMPPIParams
from step_mppi.mppi.step_mppi import StepMPPI
from step_mppi.observation.builder import ObservationBuilder
from step_mppi.observation.lidar import LidarProcessor
from step_mppi.policy.distribution_policy import DistributionPolicy
from step_mppi.track.footprint import Footprint
from step_mppi.track.map_geometry import MapGeometry
from step_mppi.track.track import Raceline


@dataclass
class System:
    cfg: Config
    raceline: Raceline
    vehicle: VehicleParams
    model: ControlStepModel
    adapter: ActionAdapter
    lidar: LidarProcessor
    builder: ObservationBuilder
    policy: DistributionPolicy
    features: SingleStepFeatures
    params: StepMPPIParams
    mppi: StepMPPI
    footprint: Footprint = None
    map_geom: MapGeometry = None
    obstacle_lidar: object = None   # ObstacleLidar (detection; policy view when lidar.source == reprojected)

    @property
    def reprojected(self) -> bool:
        return self.cfg.observation.lidar.source == "reprojected"

    def trainable_modules(self) -> dict[str, torch.nn.Module]:
        return {"policy": self.policy, "step_mppi_params": self.params}


def build_system(cfg: Config) -> System:
    device = torch.device(cfg.device)
    raceline = Raceline(cfg.paths.waypoints_path, req(cfg.paths.raceline_key, "paths.raceline_key"), device)
    vehicle = VehicleParams.from_config(cfg.vehicle)
    # PROVISIONAL (DECISIONS.md D-P3): Gym is driven through speed targets clipped at
    # adapter.speed_cmd_min, so the real car never reverses; the differentiable model
    # takes accelerations directly and, with Gym's v_min = -5, candidates braked through
    # zero entered reverse where the ST yaw dynamics diverge. The model's lower speed
    # limit is therefore aligned with the adapter's speed-command floor.
    # With the gym_pid actuator the speed command (>= speed_cmd_min) is tracked by Gym's PID,
    # which never drives the speed below it, so Gym's own v_min is kept there.
    import dataclasses as _dc
    actuator = cfg.model.actuator
    if actuator == "direct":
        v_floor = max(vehicle.v_min, float(req(cfg.adapter.speed_cmd_min, "adapter.speed_cmd_min")))
        vehicle = _dc.replace(vehicle, v_min=v_floor)
    adapter = ActionAdapter(cfg)
    vc = cfg.vehicle
    model = ControlStepModel(vehicle, req(cfg.sim.physics_dt, "sim.physics_dt"), cfg.sim.substeps, actuator,
                             adapter, (float(vc.a_max), float(vc.v_max), float(vc.v_min)),
                             int(cfg.sim.steer_delay_buffer))
    map_geom = MapGeometry(cfg, device)
    footprint = Footprint(cfg)
    lidar = LidarProcessor(cfg)
    from step_mppi.observation.obstacle_points import ObstacleLidar
    obstacle_lidar = ObstacleLidar(cfg, lidar, map_geom)     # detection always available
    if cfg.observation.lidar.source not in ("frozen", "reprojected"):
        raise ValueError(f"observation.lidar.source must be frozen|reprojected, got {cfg.observation.lidar.source}")
    builder = ObservationBuilder(cfg, raceline)
    in_ch = len(cfg.observation.lidar.channels) if cfg.observation.lidar.source == "reprojected" else 1
    policy = DistributionPolicy.from_config(cfg, builder.aux_dim, in_ch).to(device)
    features = SingleStepFeatures(cfg, raceline, footprint, map_geom)
    params = StepMPPIParams.from_config(cfg, features.names).to(device)
    lo, hi = cfg.action.bounds()
    mppi = StepMPPI(model, features, params, lo, hi, clamp_samples=bool(cfg.step_mppi.clamp_samples))
    return System(cfg, raceline, vehicle, model, adapter, lidar, builder,
                  policy, features, params, mppi, footprint, map_geom, obstacle_lidar)
