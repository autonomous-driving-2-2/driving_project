"""[PAPER] Online Step-MPPI controller (inference).

Each control step:
    1. build the policy observation (LiDAR, raceline reference, v/x/y/IMU, command history)
    2. z = pi_theta(obs)                          mean and std
    3. K reparameterised candidates
    4. one-step prediction per candidate with the differentiable model (no grad here)
    5. learned single-step cost per candidate
    6. softmax weights with the learned temperature
    7. weighted action u = [a, d_delta]
    8. adapter -> Gym command [steer_cmd, speed_cmd]

The initial state used in step 4 comes from ``controller.state_source`` (UNRESOLVED
upstream): "ground_truth" (simulator state) or "observable" (delta = last steering
command, beta = 0). The policy itself only ever receives :class:`PolicyObservation`.
"""

from __future__ import annotations

import numpy as np
import torch

from step_mppi.config import req
from step_mppi.dynamics.single_track import IBETA, IDELTA
from step_mppi.observation.builder import body_velocity, push_command
from step_mppi.types import ControlOutput, CostContext


class StepMPPIController:
    def __init__(self, system, num_samples: int | None = None, seed: int = 0):
        cfg = system.cfg
        self.system = system
        self.K = num_samples or req(cfg.step_mppi.num_samples_infer, "step_mppi.num_samples_infer")
        self.state_source = req(cfg.controller.state_source, "controller.state_source")
        if self.state_source not in ("ground_truth", "observable"):
            raise ValueError(f"controller.state_source must be ground_truth|observable, got {self.state_source}")
        self.v_scale = float(req(cfg.objective.reference_speed_scale, "objective.reference_speed_scale"))
        self.L = req(cfg.observation.command_history.length, "observation.command_history.length")
        self.gen = torch.Generator().manual_seed(seed)
        self.hist = None
        self.prev_bv = None
        self.last_obstacle_points = None

    def reset(self, sim_state: np.ndarray, initial_cmd: tuple[float, float] = (0.0, 0.0)) -> None:
        x = torch.as_tensor(sim_state, dtype=torch.float32).unsqueeze(0)
        self.hist = torch.tensor([[list(initial_cmd)] * self.L], dtype=torch.float32)
        self.prev_bv = body_velocity(x)

    @torch.no_grad()
    def act(self, sim_state: np.ndarray, scan: np.ndarray) -> ControlOutput:
        """``sim_state`` provides pose/speed/IMU-equivalent quantities for the observation (and the
        full state only when state_source == ground_truth); ``scan`` is the raw 1080-beam scan."""
        s = self.system
        x = torch.as_tensor(sim_state, dtype=torch.float32).unsqueeze(0)
        pose = sim_state[[0, 1, 4]]
        pooled = s.lidar.preprocess_scan(scan)
        pts, mask = s.lidar.scan_world_points(pooled, pose)
        opts, omask = s.obstacle_lidar.detect(scan, pose)
        opts, omask = torch.from_numpy(opts).unsqueeze(0), torch.from_numpy(omask).unsqueeze(0)
        self.last_obstacle_points = (opts[0], omask[0])
        if s.reprojected:
            lidar = s.obstacle_lidar.view(x, opts, omask)
        else:
            lidar = torch.from_numpy(pooled).unsqueeze(0)
        obs = s.builder.build(x, self.prev_bv, self.hist, lidar, self.v_scale)
        dist = s.policy(obs)
        x_pred = x.clone()
        if self.state_source == "observable":
            x_pred[:, IDELTA] = self.hist[:, -1, 0]
            x_pred[:, IBETA] = 0.0
        ctx = CostContext(lidar_points=torch.from_numpy(pts).unsqueeze(0),
                          lidar_mask=torch.from_numpy(mask).unsqueeze(0), v_ref_scale=self.v_scale,
                          obstacle_points=opts, obstacle_mask=omask)
        out = s.mppi(x_pred, dist, ctx, self.K, self.gen, self.hist[:, -1])
        cmd = s.adapter.to_gym(out.action, x[:, 3], self.hist[:, -1])
        self.prev_bv = body_velocity(x)
        self.hist = push_command(self.hist, cmd)
        return ControlOutput(action=out.action[0], gym_action=cmd[0], dist=dist, mppi=out)
