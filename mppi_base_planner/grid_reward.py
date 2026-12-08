"""Grid-map reward terms for RL fine-tuning of the student controller.

Python port of our C++ stack's clearance grid (race_stack controller_cpp/include/clearance_grid.hpp):
exact Euclidean distance transform of the occupancy map, wall surface on the occupied pixel's
edge (minus half a pixel). Per obstacle layout the boxes are rasterised into the same grid, so
one lookup gives the distance to the nearest wall or obstacle.

Used only to compute rewards (privileged, simulator side). The controller input stays the
#13 planner path + lidar + IMU, unchanged.

Terms per control tick:
  track  : lateral distance from the car to the planner path it is following [m]
  margin : body margin = min over the body centre line (same 9 points as our MPPI tracker)
           of grid distance (9 points along the gym body), minus the half width 0.155 m [m] (<0 = touching)
  valid  : 1 if the planner path itself keeps our DP planner's hard clearance (0.18 m from
           the centre line) over its first `check_len` m, else 0. Following an unsafe path
           is not rewarded.
"""

from __future__ import annotations

import math

import numpy as np
import yaml
from PIL import Image
from scipy.ndimage import distance_transform_edt

BODY_X = tuple(np.linspace(-0.29, 0.29, 9))   # gym car box (0.58 x 0.31) is centred on the state point
HALF_WIDTH = 0.155
HARD_CLEARANCE = 0.18                                                   # raceline_avoider.hpp hard_clearance


class GridMap:
    def __init__(self, map_stem: str):
        meta = yaml.safe_load(open(map_stem + ".yaml"))
        img = np.asarray(Image.open(map_stem + ".png").convert("L"), dtype=np.float32)
        self.res = float(meta["resolution"])
        self.ox, self.oy = float(meta["origin"][0]), float(meta["origin"][1])
        thr = float(meta.get("occupied_thresh", 0.65))
        occ = (255.0 - img) / 255.0 > thr if not meta.get("negate", 0) else img / 255.0 > thr
        self.wall = np.flipud(occ)                     # rows = y upward, cols = x
        self.h, self.w = self.wall.shape
        self._key, self._dist = None, None
        self.set_boxes([])

    def set_boxes(self, boxes) -> None:
        key = tuple(tuple(round(float(v), 4) for v in b) for b in boxes)
        if key == self._key:
            return
        occ = self.wall.copy()
        if boxes:
            ys, xs = np.mgrid[0:self.h, 0:self.w]
            for x, y, th, L, W in boxes:
                c0 = int((x - L - self.ox) / self.res); c1 = int((x + L - self.ox) / self.res) + 1
                r0 = int((y - L - self.oy) / self.res); r1 = int((y + L - self.oy) / self.res) + 1
                c0, r0 = max(c0, 0), max(r0, 0)
                px = self.ox + (xs[r0:r1, c0:c1] + 0.5) * self.res - x
                py = self.oy + (ys[r0:r1, c0:c1] + 0.5) * self.res - y
                u = math.cos(th) * px + math.sin(th) * py
                v = -math.sin(th) * px + math.cos(th) * py
                occ[r0:r1, c0:c1] |= (np.abs(u) <= L / 2) & (np.abs(v) <= W / 2)
        self._dist = np.maximum(0.0, (distance_transform_edt(~occ) - 0.5) * self.res).astype(np.float32)
        self._key = key

    def distance(self, xy: np.ndarray) -> np.ndarray:
        c = np.floor((xy[..., 0] - self.ox) / self.res).astype(int)
        r = np.floor((xy[..., 1] - self.oy) / self.res).astype(int)
        ok = (c >= 0) & (r >= 0) & (c < self.w) & (r < self.h)
        out = np.zeros(c.shape, np.float32)
        out[ok] = self._dist[r[ok], c[ok]]
        return out

    def body_margin(self, x: float, y: float, yaw: float) -> float:
        bx = np.asarray(BODY_X)
        pts = np.stack([x + bx * math.cos(yaw), y + bx * math.sin(yaw)], -1)
        return float(self.distance(pts).min()) - HALF_WIDTH


def path_terms(grid: GridMap, path_xy: np.ndarray, car_xy, check_len: float = 3.0):
    """(lateral tracking error [m], planner path valid 0/1)."""
    p = np.asarray(path_xy, dtype=np.float64)[:, :2]
    if len(p) < 2:
        return 0.0, 0
    q = np.asarray(car_xy, dtype=np.float64)
    a, b = p[:-1], p[1:]
    ab = b - a
    t = np.clip(((q - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-9), 0.0, 1.0)
    e = float(np.min(np.hypot(*(a + t[:, None] * ab - q).T)))
    seg = np.r_[0.0, np.cumsum(np.hypot(*ab.T))]
    near = p[seg <= check_len]
    valid = int(len(near) == 0 or float(grid.distance(near).min()) >= HARD_CLEARANCE)
    return e, valid
