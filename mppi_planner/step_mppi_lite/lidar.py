"""라이다 전처리: 원시 스캔 → 전방 빔만 잘라 min-pool (step_mppi.observation.lidar 와 같은 식)."""

from __future__ import annotations

import numpy as np


class LidarProcessor:
    def __init__(self, n_raw: int, fov: float, first: int, last: int, beams: int, max_range: float):
        if (last - first) % beams:
            raise ValueError("forward beam span must be a multiple of the pooled beam count")
        self.n_raw, self.first, self.last, self.beams, self.max_range = n_raw, first, last, beams, max_range
        self.pool = (last - first) // beams
        raw_angles = np.linspace(-fov / 2, fov / 2, n_raw)
        self.fwd_angles = raw_angles[first:last]
        self.bin_angles = self.fwd_angles.reshape(beams, self.pool).mean(1)

    def preprocess_scan(self, scan: np.ndarray) -> np.ndarray:
        """(n_raw,) 거리 [m] → (beams,) [0, 1] (max_range 로 나눔)."""
        s = np.nan_to_num(np.asarray(scan, dtype=np.float64), nan=self.max_range,
                          posinf=self.max_range, neginf=0.0)
        s = np.clip(s, 0.0, self.max_range) / self.max_range
        return s[self.first:self.last].reshape(self.beams, self.pool).min(1).astype(np.float32)
