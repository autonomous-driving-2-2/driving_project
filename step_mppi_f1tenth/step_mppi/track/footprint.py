"""[EXTENSION] Collision footprint matching the installed Gym's iTTC check.

Gym declares a collision when a beam's range reaches ``side_distances`` measured from the
*laser* (0.27 m ahead of the CoG): the box half-length is (lf + lr)/2 = 0.165 m and the
half-width is width/2 = 0.155 m, centred on the laser. That box is covered by circles
whose centres lie on the heading axis at ``offsets`` (m ahead of the CoG) with ``radius``.

Clearances (positive = free): circle surface to obstacle boxes / detected points / walls.
"""

from __future__ import annotations

import torch

from step_mppi.dynamics.single_track import IPSI, IX, IY


class Footprint:
    def __init__(self, cfg):
        fc = cfg.footprint
        self.offsets = [float(o) for o in fc.offsets]
        self.radius = float(fc.radius)

    def centers(self, x: torch.Tensor) -> torch.Tensor:
        """(..., 7) -> (..., C, 2) circle centres."""
        off = torch.tensor(self.offsets, dtype=x.dtype, device=x.device)
        c, s = torch.cos(x[..., IPSI]).unsqueeze(-1), torch.sin(x[..., IPSI]).unsqueeze(-1)
        return torch.stack([x[..., IX].unsqueeze(-1) + off * c, x[..., IY].unsqueeze(-1) + off * s], -1)

    def wall_clearance(self, x: torch.Tensor, map_geom) -> torch.Tensor:
        """Smallest circle-to-wall clearance (...)."""
        return (map_geom.wall_distance(self.centers(x)) - self.radius).min(-1).values

    def box_clearance(self, x: torch.Tensor, boxes: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Smallest circle-to-box clearance. ``boxes`` (..., O, 5) / ``mask`` (..., O) broadcast with x's batch."""
        from step_mppi.track.obstacles import point_box_signed_distance

        sd = point_box_signed_distance(self.centers(x), boxes)          # (..., C, O)
        sd = torch.where(mask.unsqueeze(-2), sd, torch.full_like(sd, 100.0))
        return sd.min(-1).values.min(-1).values - self.radius

    def point_clearance(self, x: torch.Tensor, pts: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Smallest circle-to-point clearance. ``pts`` (..., P, 2) / ``mask`` (..., P)."""
        c = self.centers(x)                                              # (..., C, 2)
        d = torch.linalg.norm(c.unsqueeze(-2) - pts.unsqueeze(-3) + 1e-9, dim=-1)   # (..., C, P)
        d = torch.where(mask.unsqueeze(-2), d, torch.full_like(d, 100.0))
        return d.min(-1).values.min(-1).values - self.radius
