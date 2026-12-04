"""Static map geometry (runtime-legal map knowledge): wall distance field and wall-only ray casting.

Uses the installed Gym's own ``ScanSimulator2D`` on the simulator map (``<map>_orig``) so
the binarisation, distance transform and ray tracer are exactly Gym's.

    wall_distance(xy)  torch, bilinear in the distance transform -> differentiable in xy
    raycast(poses)     NumPy/numba, forward beams only (no obstacles: map walls only)
"""

from __future__ import annotations

import numpy as np
import torch


class MapGeometry:
    def __init__(self, cfg, device="cpu"):
        from f110_gym.envs.laser_models import ScanSimulator2D, get_scan

        self._get_scan = get_scan
        n_raw = int(cfg.sim.num_beams)
        self.sim = ScanSimulator2D(n_raw, float(cfg.sim.fov))
        self.sim.set_map(cfg.paths.sim_map_stem + ".yaml", ".png")
        s = self.sim
        lc = cfg.observation.lidar
        self.first, self.last = int(lc.first_beam), int(lc.last_beam)
        nb = self.last - self.first
        if (self.first + self.last - 1) != n_raw - 1:
            raise ValueError("forward beam span must be centred on the scan for the partial ray cast")
        self.n_fwd = nb
        self.fov_fwd = (nb - 1) * s.angle_increment
        self.lidar_offset = float(cfg.sim.lidar_offset)
        self.res = float(s.map_resolution)
        self.ox, self.oy = float(s.orig_x), float(s.orig_y)
        if abs(s.orig_s) > 1e-9:
            raise NotImplementedError("rotated map origins are not supported")
        self.dt = torch.as_tensor(s.dt, dtype=torch.float32, device=device)   # (rows=y, cols=x)
        self.h, self.w = self.dt.shape

    # ------------------------------------------------------------------ torch
    def wall_distance(self, xy: torch.Tensor) -> torch.Tensor:
        """Distance (m) from ``xy`` (..., 2) to the nearest wall pixel, bilinear, differentiable.

        Gym looks up the cell containing the point (cell centres at +0.5); bilinear
        interpolation between cell values is a smooth version of that lookup.
        """
        c = (xy[..., 0] - self.ox) / self.res - 0.5
        r = (xy[..., 1] - self.oy) / self.res - 0.5
        c = c.clamp(0, self.w - 1.001)
        r = r.clamp(0, self.h - 1.001)
        c0, r0 = torch.floor(c).detach(), torch.floor(r).detach()
        tc, tr = c - c0, r - r0
        c0, r0 = c0.long(), r0.long()
        d = self.dt
        v00, v01 = d[r0, c0], d[r0, c0 + 1]
        v10, v11 = d[r0 + 1, c0], d[r0 + 1, c0 + 1]
        return (v00 * (1 - tc) + v01 * tc) * (1 - tr) + (v10 * (1 - tc) + v11 * tc) * tr

    # ------------------------------------------------------------------ numpy
    def raycast(self, poses: np.ndarray) -> np.ndarray:
        """Wall-only forward scan at CoG poses (N, 3) [x, y, yaw] -> (N, n_fwd) metres."""
        s = self.sim
        out = np.empty((poses.shape[0], self.n_fwd))
        for i, (x, y, yaw) in enumerate(poses):
            lp = np.array([x + self.lidar_offset * np.cos(yaw), y + self.lidar_offset * np.sin(yaw), yaw])
            out[i] = self._get_scan(lp, s.theta_dis, self.fov_fwd, self.n_fwd, s.theta_index_increment, s.sines,
                                    s.cosines, s.eps, s.orig_x, s.orig_y, s.orig_c, s.orig_s, s.map_height,
                                    s.map_width, s.map_resolution, s.dt, s.max_range)
        return out
