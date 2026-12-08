"""맵 벽 거리장 (학습 시작 상태를 고를 때만 씀, 주행 관측에는 안 씀).

Gym 의 ScanSimulator2D 를 시뮬레이터 맵 (<map>_orig) 에 그대로 써서 이진화·거리 변환이 Gym 과 같다.
"""

from __future__ import annotations

import torch


class MapGeometry:
    def __init__(self, cfg):
        from f110_gym.envs.laser_models import ScanSimulator2D

        s = ScanSimulator2D(int(cfg.sim.num_beams), float(cfg.sim.fov))
        s.set_map(cfg.paths.sim_map_stem + ".yaml", ".png")
        if abs(s.orig_s) > 1e-9:
            raise NotImplementedError("rotated map origins are not supported")
        self.res, self.ox, self.oy = float(s.map_resolution), float(s.orig_x), float(s.orig_y)
        self.dt = torch.as_tensor(s.dt, dtype=torch.float32)   # (행 = y, 열 = x)
        self.h, self.w = self.dt.shape

    def wall_distance(self, xy: torch.Tensor) -> torch.Tensor:
        """xy (..., 2) 에서 가장 가까운 벽 픽셀까지 거리 [m]. 셀 값 사이 쌍선형 보간 (Gym 은 셀 중심 +0.5)."""
        c = ((xy[..., 0] - self.ox) / self.res - 0.5).clamp(0, self.w - 1.001)
        r = ((xy[..., 1] - self.oy) / self.res - 0.5).clamp(0, self.h - 1.001)
        c0, r0 = torch.floor(c).detach(), torch.floor(r).detach()
        tc, tr = c - c0, r - r0
        c0, r0 = c0.long(), r0.long()
        d = self.dt
        v00, v01 = d[r0, c0], d[r0, c0 + 1]
        v10, v11 = d[r0 + 1, c0], d[r0 + 1, c0 + 1]
        return (v00 * (1 - tc) + v01 * tc) * (1 - tr) + (v10 * (1 - tc) + v11 * tc) * tr
