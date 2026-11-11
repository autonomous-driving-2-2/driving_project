"""Raceline geometry (map knowledge, available at runtime) in PyTorch.

Loaded from ``global_waypoints.json`` (``global_traj_wpnts_iqp``: the raceline,
user decision Q10). The file closes the loop by repeating the first point; it is
dropped here so indices wrap modulo ``N``.

Conventions: ``psi`` is the heading (checked: matches atan2 of successive points),
the left normal is ``(-sin psi, cos psi)``, ``d_left``/``d_right`` are positive
distances from the raceline to the left/right border.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch


def wrap_angle(a: torch.Tensor) -> torch.Tensor:
    """Wrap to (-pi, pi]."""
    return torch.atan2(torch.sin(a), torch.cos(a))


class Raceline:
    """Closed raceline with per-point heading, speed and track half-widths.

    Attributes (all tensors of shape (N,)): ``x, y, psi, s, v, d_left, d_right``.
    ``length`` is the closed-loop arc length (m).
    """

    def __init__(self, waypoints_file: str | Path, key: str, device: str | torch.device = "cpu"):
        with open(waypoints_file) as f:
            w = json.load(f)[key]["wpnts"]
        arr = np.array([[p["x_m"], p["y_m"], p["psi_rad"], p["s_m"], p["vx_mps"], p["d_left"], p["d_right"]]
                        for p in w], dtype=np.float64)
        self.length = float(arr[-1, 3])
        if np.hypot(arr[-1, 0] - arr[0, 0], arr[-1, 1] - arr[0, 1]) < 1e-6:
            arr = arr[:-1]
        t = torch.as_tensor(arr, dtype=torch.float32, device=device)
        self.x, self.y, self.psi, self.s, self.v, self.d_left, self.d_right = t.unbind(-1)
        self.xy = torch.stack([self.x, self.y], -1)          # (N, 2)
        self.n = self.x.shape[0]
        self.ds = self.length / self.n
        self.device = torch.device(device)

    # ------------------------------------------------------------------ queries
    def nearest_index(self, xy: torch.Tensor) -> torch.Tensor:
        """Nearest raceline index for positions ``xy`` (..., 2) -> (...) long. Not differentiable."""
        with torch.no_grad():
            d2 = ((xy.unsqueeze(-2) - self.xy) ** 2).sum(-1)   # (..., N)
            return d2.argmin(-1)

    def frenet(self, xy: torch.Tensor, idx: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Arc length ``s`` and signed lateral offset ``d`` (left +) of ``xy`` (..., 2).

        The nearest index is a discrete choice (no gradient); ``s`` and ``d`` are
        differentiable in ``xy`` through the local tangent/normal projection.
        """
        if idx is None:
            idx = self.nearest_index(xy)
        px, py, psi = self.x[idx], self.y[idx], self.psi[idx]
        dx, dy = xy[..., 0] - px, xy[..., 1] - py
        along = dx * torch.cos(psi) + dy * torch.sin(psi)
        d = -dx * torch.sin(psi) + dy * torch.cos(psi)
        s = self.s[idx] + along
        return s, d

    def interpolate(self, s: torch.Tensor) -> dict[str, torch.Tensor]:
        """Linear interpolation of the raceline at arc length ``s`` (any shape, wraps)."""
        s = torch.remainder(s, self.length)
        f = s / self.ds
        i0 = torch.floor(f).long() % self.n
        i1 = (i0 + 1) % self.n
        t = (f - torch.floor(f))
        lerp = lambda a: a[i0] * (1 - t) + a[i1] * t  # noqa: E731
        dpsi = wrap_angle(self.psi[i1] - self.psi[i0])
        return {
            "x": lerp(self.x), "y": lerp(self.y),
            "psi": wrap_angle(self.psi[i0] + t * dpsi),
            "v": lerp(self.v), "d_left": lerp(self.d_left), "d_right": lerp(self.d_right),
        }

    def points_ahead(self, xy: torch.Tensor, num: int, spacing: float,
                     idx: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        """Raceline samples at ``s0 + k*spacing`` (k = 1..num) ahead of the projection of ``xy``.

        Returns dict of tensors with shape (..., num).
        """
        s0, _ = self.frenet(xy, idx)
        ks = torch.arange(1, num + 1, device=xy.device, dtype=xy.dtype) * spacing
        return self.interpolate(s0.unsqueeze(-1) + ks)

    def boundary_violation(self, xy: torch.Tensor, margin: float,
                           idx: torch.Tensor | None = None) -> torch.Tensor:
        """Metres beyond the border minus ``margin`` (0 inside). Shape (...)."""
        _, d = self.frenet(xy, idx)
        if idx is None:
            idx = self.nearest_index(xy)
        left = torch.relu(d - (self.d_left[idx] - margin))
        right = torch.relu(-d - (self.d_right[idx] - margin))
        return left + right


def to_vehicle_frame(px: torch.Tensor, py: torch.Tensor, x: torch.Tensor, y: torch.Tensor,
                     psi: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Express world points ``(px, py)`` (..., K) in the frame of pose ``(x, y, psi)`` (...)."""
    dx, dy = px - x.unsqueeze(-1), py - y.unsqueeze(-1)
    c, s = torch.cos(psi).unsqueeze(-1), torch.sin(psi).unsqueeze(-1)
    return c * dx + s * dy, -s * dx + c * dy
