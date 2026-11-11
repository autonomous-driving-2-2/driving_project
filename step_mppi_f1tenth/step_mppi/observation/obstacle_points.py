"""[EXTENSION] Obstacle detection from the scan and the re-projected LiDAR view (user 2026-10-22).

Detection (runtime-legal: scan + known map): every forward beam with a return is turned
into a world point; a point farther than ``detect_threshold`` from the nearest map wall
is an obstacle point. At most ``max_points`` points are kept (padded + mask).

Re-projected view: obstacles are static, so their detected world points stay valid while
the car moves. At any (predicted) state the policy LiDAR is rebuilt as
    walls     = Gym ray cast on the known map at that pose (exact, no gradient)
    obstacles = detected points expressed in that pose's laser frame, binned by angle
                into the same pooled bins, min range per bin
and either combined (min of both, one channel) or kept as two channels. The same
function runs online (points from the current scan) and in training rollouts (points
from the scan at x0), so h = 0 of a rollout equals the runtime input.
"""

from __future__ import annotations

import numpy as np
import torch


class ObstacleLidar:
    def __init__(self, cfg, lidar_proc, map_geom):
        lc = cfg.observation.lidar
        oc = cfg.observation.obstacles
        self.lp, self.mg = lidar_proc, map_geom
        self.max_range = float(lc.max_range)
        self.threshold = float(oc.detect_threshold)
        self.max_points = int(oc.max_points)
        self.channels = list(lc.channels)
        self.norm_range = float(lc.norm_range) if lc.norm_range else self.max_range
        for c in self.channels:
            if c not in ("combined", "walls", "obstacles"):
                raise ValueError(f"unknown lidar channel {c}")
        self.offset = float(cfg.sim.lidar_offset)
        n_raw, fov = int(cfg.sim.num_beams), float(cfg.sim.fov)
        raw = np.linspace(-fov / 2, fov / 2, n_raw)
        self.fwd_angles = raw[lidar_proc.first:lidar_proc.last]
        inc = raw[1] - raw[0]
        self.bin_lo = float(self.fwd_angles[0] - inc / 2)
        self.bin_w = float(inc * lidar_proc.pool)
        self.beams = lidar_proc.beams

    # ------------------------------------------------------------- detection
    def detect(self, scan: np.ndarray, pose: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Raw scan (n_raw,) at CoG pose [x, y, yaw] -> obstacle world points (P, 2), mask (P,)."""
        r = np.nan_to_num(np.asarray(scan, dtype=np.float64)[self.lp.first:self.lp.last], nan=self.max_range,
                          posinf=self.max_range, neginf=0.0)
        x, y, yaw = pose
        lx, ly = x + self.offset * np.cos(yaw), y + self.offset * np.sin(yaw)
        ang = yaw + self.fwd_angles
        pts = np.stack([lx + r * np.cos(ang), ly + r * np.sin(ang)], -1)
        valid = r < 0.99 * self.max_range
        with torch.no_grad():
            wd = self.mg.wall_distance(torch.as_tensor(pts, dtype=torch.float32)).numpy()
        sel = np.nonzero(valid & (wd > self.threshold))[0]
        if sel.size > self.max_points:
            sel = sel[np.linspace(0, sel.size - 1, self.max_points).round().astype(int)]
        out = np.zeros((self.max_points, 2), dtype=np.float32)
        mask = np.zeros(self.max_points, dtype=bool)
        out[:sel.size] = pts[sel]
        mask[:sel.size] = True
        return out, mask

    # ------------------------------------------------------------- policy view
    def obstacle_ranges(self, x: torch.Tensor, pts: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Binned obstacle ranges (B, beams) in metres at states ``x`` (B, 7). No gradient."""
        with torch.no_grad():
            yaw = x[:, 4]
            lx = x[:, 0] + self.offset * torch.cos(yaw)
            ly = x[:, 1] + self.offset * torch.sin(yaw)
            dx, dy = pts[..., 0] - lx[:, None], pts[..., 1] - ly[:, None]
            c, s = torch.cos(yaw)[:, None], torch.sin(yaw)[:, None]
            px, py = c * dx + s * dy, -s * dx + c * dy
            r = torch.sqrt(px ** 2 + py ** 2)
            a = torch.atan2(py, px)
            b = torch.floor((a - self.bin_lo) / self.bin_w).long()
            ok = mask & (b >= 0) & (b < self.beams) & (r < self.max_range)
            r = torch.where(ok, r, torch.full_like(r, self.max_range))
            b = torch.where(ok, b, torch.zeros_like(b))
            out = torch.full((x.shape[0], self.beams), self.max_range, dtype=x.dtype)
            return out.scatter_reduce(1, b, r, reduce="amin", include_self=True)

    def wall_ranges(self, x: torch.Tensor) -> torch.Tensor:
        """Map-only pooled ranges (B, beams) in metres at states ``x``. No gradient."""
        poses = x[:, [0, 1, 4]].detach().double().numpy()
        raw = np.clip(self.mg.raycast(poses), 0.0, self.max_range)
        pooled = raw.reshape(raw.shape[0], self.beams, self.lp.pool).min(-1)
        return torch.as_tensor(pooled, dtype=x.dtype)

    def view(self, x: torch.Tensor, pts: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Policy LiDAR (B, C, beams) normalised to [0, 1]."""
        walls = self.wall_ranges(x)
        obs = self.obstacle_ranges(x, pts, mask)
        ch = {"walls": walls, "obstacles": obs, "combined": torch.minimum(walls, obs)}
        return torch.stack([ch[c] for c in self.channels], 1).clamp(max=self.norm_range) / self.norm_range

