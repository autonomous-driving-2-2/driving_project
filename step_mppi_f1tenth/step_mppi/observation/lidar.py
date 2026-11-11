"""[EXTENSION] LiDAR handling (the paper has no LiDAR input).

``preprocess_scan`` follows mk_1 (``f1tenth_skrl_wrapper._preprocess_lidar``): replace
NaN/inf, clip and divide by ``max_range``, take the forward beams
``[first_beam, last_beam)`` and min-pool them into ``beams`` bins.

``scan_world_points`` turns the same pooled bins into world-frame points (bin-centre
angle, pooled range) for the runtime-legal clearance feature of the single-step cost.

Training (user decision Q8): the scan is captured once at the start of a training
rollout and reused unchanged for all H steps. No gradient flows through the LiDAR
input (it is a constant w.r.t. the predicted states), and the scan becomes stale as
the predicted car moves; both are accepted limitations of this decision.
"""

from __future__ import annotations

import numpy as np
import torch

from step_mppi.config import req


class LidarProcessor:
    def __init__(self, cfg):
        lc = cfg.observation.lidar
        self.beams = req(lc.beams, "observation.lidar.beams")
        self.first = req(lc.first_beam, "observation.lidar.first_beam")
        self.last = req(lc.last_beam, "observation.lidar.last_beam")
        self.max_range = req(lc.max_range, "observation.lidar.max_range")
        if req(lc.pool, "observation.lidar.pool") != "min":
            raise ValueError("only min-pooling is implemented")
        n_raw = req(cfg.sim.num_beams, "sim.num_beams")
        fov = req(cfg.sim.fov, "sim.fov")
        self.offset = req(cfg.sim.lidar_offset, "sim.lidar_offset")
        if (self.last - self.first) % self.beams:
            raise ValueError("forward beam span must be a multiple of the pooled beam count")
        self.pool = (self.last - self.first) // self.beams
        raw_angles = np.linspace(-fov / 2, fov / 2, n_raw)
        self.bin_angles = raw_angles[self.first:self.last].reshape(self.beams, self.pool).mean(1)

    def preprocess_scan(self, scan: np.ndarray) -> np.ndarray:
        """(1080,) metres -> (beams,) in [0, 1]."""
        s = np.nan_to_num(np.asarray(scan, dtype=np.float64), nan=self.max_range,
                          posinf=self.max_range, neginf=0.0)
        s = np.clip(s, 0.0, self.max_range) / self.max_range
        return s[self.first:self.last].reshape(self.beams, self.pool).min(1).astype(np.float32)

    def scan_world_points(self, pooled: np.ndarray, pose: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Pooled bins -> world points (beams, 2) and validity mask (no-return bins invalid)."""
        r = pooled.astype(np.float64) * self.max_range
        x, y, yaw = pose
        lx, ly = x + self.offset * np.cos(yaw), y + self.offset * np.sin(yaw)
        ang = yaw + self.bin_angles
        pts = np.stack([lx + r * np.cos(ang), ly + r * np.sin(ang)], -1).astype(np.float32)
        return pts, (r < 0.99 * self.max_range)


def min_distance_to_points(xy: torch.Tensor, pts: torch.Tensor, mask: torch.Tensor,
                           far: float = 100.0) -> torch.Tensor:
    """Smallest distance from ``xy`` (..., 2) to valid points (..., P, 2) -> (...)."""
    d = torch.linalg.norm(xy.unsqueeze(-2) - pts + 1e-9, dim=-1)
    d = torch.where(mask, d, torch.full_like(d, far))
    return d.min(-1).values
