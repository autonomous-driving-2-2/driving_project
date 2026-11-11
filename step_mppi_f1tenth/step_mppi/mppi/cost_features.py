"""Explicit single-step cost features  f(x_{h+1}, u_h; r_{h+1}).

[PAPER] The learned single-step cost is a linear combination of *known* features with
learnable weights. Which features to use is UNRESOLVED with the user; this module
offers a registry and the config selects a subset (``step_mppi.cost_features``).

Every feature here is runtime-legal (map/raceline, the latest LiDAR points, the
candidate and the current state), so the same cost runs online and in training:

    lateral_sq        d^2, signed raceline offset of the predicted position   [PAPER-style tracking]
    heading_sq        wrap(psi - psi_raceline)^2                              [PAPER-style tracking]
    speed_sq          (v - s_v * v_raceline)^2                                [PAPER-style tracking]
    accel_sq          a^2                                                     [PAPER] input effort
    ddelta_sq         d_delta^2                                               [PAPER] input effort
    boundary_viol_sq  ReLU(beyond border - margin)^2                          [PAPER] soft track constraint
    clearance_viol_sq ReLU(car_radius - distance to nearest obstacle)^2       [EXTENSION]
                      obstacle source: "lidar_points" (default, runtime-legal)
                      or "privileged" boxes (explicit opt-in, breaks the separation)
    progress_neg      -(s_{h+1} - s_h)                                        [EXTENSION]
    obstacle_fp_sq    ReLU(obstacle_margin - footprint clearance to detected obstacle points)^2   [EXTENSION]
                      (Gym-matched footprint circles; obstacle points from the scan with walls removed)
    wall_fp_sq        ReLU(wall_margin - footprint clearance to the map walls)^2                   [EXTENSION]

Features are divided by ``feature_scales`` so that softmax-normalised weights
compare quantities of similar magnitude.
"""

from __future__ import annotations

import torch

from step_mppi.config import req
from step_mppi.dynamics.single_track import IPSI, IV, IX, IY
from step_mppi.observation.lidar import min_distance_to_points
from step_mppi.track.obstacles import min_clearance_to_boxes
from step_mppi.track.track import Raceline, wrap_angle
from step_mppi.types import CostContext

FEATURES = ("lateral_sq", "heading_sq", "speed_sq", "accel_sq", "ddelta_sq",
            "boundary_viol_sq", "clearance_viol_sq", "progress_neg", "obstacle_fp_sq", "wall_fp_sq")


class SingleStepFeatures:
    def __init__(self, cfg, raceline: Raceline, footprint=None, map_geom=None):
        sc = cfg.step_mppi
        self.footprint, self.map_geom = footprint, map_geom
        self.obs_margin, self.wall_margin = float(sc.obstacle_margin), float(sc.wall_margin)
        self.names = list(req(sc.cost_features, "step_mppi.cost_features"))
        for n in self.names:
            if n not in FEATURES:
                raise ValueError(f"unknown cost feature '{n}' (known: {FEATURES})")
        scales = req(sc.feature_scales, "step_mppi.feature_scales")
        self.scales = torch.tensor([float(scales[n]) for n in self.names])
        self.raceline = raceline
        self.margin = req(sc.boundary_margin, "step_mppi.boundary_margin") if (
            "boundary_viol_sq" in self.names) else None
        self.radius = req(sc.car_radius, "step_mppi.car_radius") if "clearance_viol_sq" in self.names else None
        self.source = req(sc.clearance_source, "step_mppi.clearance_source") if (
            "clearance_viol_sq" in self.names) else None

    @property
    def dim(self) -> int:
        return len(self.names)

    def __call__(self, x_next: torch.Tensor, u: torch.Tensor, x_curr: torch.Tensor,
                 ctx: CostContext) -> torch.Tensor:
        """Features of K candidates.

        Args:
            x_next: (B, K, 7) one-step predictions.
            u: (B, K, 2) candidates [a, d_delta].
            x_curr: (B, 7) current state.
            ctx: runtime context (LiDAR points, speed scale).
        Returns:
            (B, K, F) scaled features.
        """
        rl = self.raceline
        xy = torch.stack([x_next[..., IX], x_next[..., IY]], -1)
        idx = rl.nearest_index(xy)
        s, d = rl.frenet(xy, idx)
        out = []
        for n in self.names:
            if n == "lateral_sq":
                f = d ** 2
            elif n == "heading_sq":
                f = wrap_angle(x_next[..., IPSI] - rl.psi[idx]) ** 2
            elif n == "speed_sq":
                f = (x_next[..., IV] - ctx.v_ref_scale * rl.v[idx]) ** 2
            elif n == "accel_sq":
                f = u[..., 0] ** 2
            elif n == "ddelta_sq":
                f = u[..., 1] ** 2
            elif n == "boundary_viol_sq":
                f = rl.boundary_violation(xy, self.margin, idx) ** 2
            elif n == "clearance_viol_sq":
                f = torch.relu(self.radius - self._clearance(xy, ctx)) ** 2
            elif n == "obstacle_fp_sq":
                if ctx.obstacle_points is None:
                    raise ValueError("obstacle_fp_sq needs ctx.obstacle_points")
                c = self.footprint.point_clearance(x_next, ctx.obstacle_points.unsqueeze(1),
                                                   ctx.obstacle_mask.unsqueeze(1))
                f = torch.relu(self.obs_margin - c) ** 2
            elif n == "wall_fp_sq":
                f = torch.relu(self.wall_margin - self.footprint.wall_clearance(x_next, self.map_geom)) ** 2
            elif n == "progress_neg":
                s0, _ = rl.frenet(x_curr[..., [IX, IY]])
                ds = torch.remainder(s - s0.unsqueeze(-1) + rl.length / 2, rl.length) - rl.length / 2
                f = -ds
            out.append(f)
        return torch.stack(out, -1) / self.scales.to(x_next)

    def _clearance(self, xy: torch.Tensor, ctx: CostContext) -> torch.Tensor:
        if self.source == "lidar_points":
            if ctx.lidar_points is None:
                raise ValueError("clearance_source=lidar_points needs ctx.lidar_points")
            return min_distance_to_points(xy, ctx.lidar_points.unsqueeze(1), ctx.lidar_mask.unsqueeze(1))
        if self.source == "privileged":
            if ctx.boxes is None:
                raise ValueError("clearance_source=privileged needs ctx.boxes")
            return min_clearance_to_boxes(xy, ctx.boxes.unsqueeze(1), ctx.box_mask.unsqueeze(1))
        raise ValueError(f"unknown clearance_source {self.source}")
