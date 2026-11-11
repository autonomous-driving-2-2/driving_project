"""맵 벽 거리장 (장애물 점 검출용). Gym 의 ScanSimulator2D 로 맵을 읽어 같은 이진화·거리변환을 쓴다
(step_mppi.track.map_geometry.wall_distance 와 같은 식)."""

from __future__ import annotations

import torch


class MapGeometry:
    def __init__(self, map_yaml: str, n_raw: int, fov: float):
        from f110_gym.envs.laser_models import ScanSimulator2D

        s = ScanSimulator2D(n_raw, fov)
        s.set_map(map_yaml, ".png")
        if abs(s.orig_s) > 1e-9:
            raise NotImplementedError("rotated map origins are not supported")
        self.res = float(s.map_resolution)
        self.ox, self.oy = float(s.orig_x), float(s.orig_y)
        self.dt = torch.as_tensor(s.dt, dtype=torch.float32)          # (rows=y, cols=x)
        self.h, self.w = self.dt.shape

    def wall_distance(self, xy: torch.Tensor) -> torch.Tensor:
        """xy (..., 2) 에서 가장 가까운 벽까지 거리 [m], 쌍선형 보간."""
        c = ((xy[..., 0] - self.ox) / self.res - 0.5).clamp(0, self.w - 1.001)
        r = ((xy[..., 1] - self.oy) / self.res - 0.5).clamp(0, self.h - 1.001)
        c0, r0 = torch.floor(c), torch.floor(r)
        tc, tr = c - c0, r - r0
        c0, r0 = c0.long(), r0.long()
        d = self.dt
        v00, v01 = d[r0, c0], d[r0, c0 + 1]
        v10, v11 = d[r0 + 1, c0], d[r0 + 1, c0 + 1]
        return (v00 * (1 - tc) + v01 * tc) * (1 - tr) + (v10 * (1 - tc) + v11 * tc) * tr
