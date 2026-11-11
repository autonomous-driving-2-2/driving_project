"""Long-horizon training objective (the paper's L_policy), separate from the learned single-step cost.

    L = 1/(M H) sum_i sum_h [ c(x_{h+1}, u_h; r_{h+1}) - gamma * H(z_h) ]         [PAPER]

Stage cost c (weights are config, UNRESOLVED upstream):
    [PAPER]     Q_pos ||p - p_ref||^2 (or, with Q.lat/Q.lon, Q_lat e_lat^2 + Q_lon e_lon^2 in the
                reference frame; time_indexed only) + Q_heading wrap(psi - psi_ref)^2 + Q_speed (v - v_ref)^2
                + R_a a^2 + R_ddelta d_delta^2
    [PAPER]     soft constraints as ReLU^2 penalties: track border, speed and steering bounds
    [EXTENSION] obstacle clearance from the *privileged* boxes (simulator ground truth)
    [EXTENSION 2026-10-22, optional keys]
        penalties.obstacle_fp  ReLU(obstacle_margin - Gym-footprint clearance to the boxes)^2
        penalties.wall_fp      ReLU(wall_margin - Gym-footprint clearance to the map walls)^2
        penalties.obstacle_soft ReLU(obstacle_soft_margin - footprint clearance to the boxes)^2 (wide, weak)
        penalties.obstacle_lat  ReLU(1 - |s - s_o|/window) * ReLU(width - |d - d_o|)^2 in raceline frenet
                                coordinates of the footprint centre: a purely *lateral* push while passing an
                                obstacle (the box-distance gradient of a head-on approach points backwards,
                                i.e. it teaches braking rather than steering around)
        Q.progress             -Q_progress * (s_{h+1} - s_h)   (arc-length progress reward, m)

Reference r_h:
    "time_indexed" — the raceline point the car would reach at time h when driving the
                     (scaled) raceline speed profile from s0 (paper-style tracking target)
    "projected"    — the raceline point nearest to the predicted position (position error
                     becomes the lateral offset)
"""

from __future__ import annotations

import torch

from step_mppi.config import req
from step_mppi.dynamics.single_track import IDELTA, IPSI, IV, IX, IY
from step_mppi.track.obstacles import min_clearance_to_boxes
from step_mppi.track.track import Raceline, wrap_angle
from step_mppi.types import PrivilegedInfo, RolloutResult


def time_indexed_reference_s(raceline: Raceline, s0: torch.Tensor, horizon: int, dt: float,
                             v_scale: float) -> torch.Tensor:
    """Arc lengths (B, H+1) reached by driving ``v_scale * v_raceline(s)`` from ``s0``. No gradient."""
    with torch.no_grad():
        s = [s0]
        for _ in range(horizon):
            v = raceline.interpolate(s[-1])["v"] * v_scale
            s.append(s[-1] + v * dt)
        return torch.stack(s, 1)


class LongHorizonObjective:
    def __init__(self, cfg, raceline: Raceline, footprint=None, map_geom=None):
        oc = cfg.objective
        self.raceline = raceline
        self.footprint, self.map_geom = footprint, map_geom
        self.obs_margin, self.wall_margin = float(oc.obstacle_margin), float(oc.wall_margin)
        self.obs_soft_margin = float(oc.obstacle_soft_margin)
        self.lat_width, self.lat_window = float(oc.obstacle_lat_width), float(oc.obstacle_lat_window)
        self.mode = req(oc.reference_mode, "objective.reference_mode")
        if self.mode not in ("time_indexed", "projected"):
            raise ValueError(f"objective.reference_mode must be time_indexed|projected, got {self.mode}")
        self.v_scale = float(req(oc.reference_speed_scale, "objective.reference_speed_scale"))
        self.Q = req(oc.Q, "objective.Q")
        self.R = req(oc.R, "objective.R")
        self.pen = req(oc.penalties, "objective.penalties")
        self.gamma = float(req(oc.entropy_coef, "objective.entropy_coef"))
        self.margin = float(req(cfg.step_mppi.boundary_margin, "step_mppi.boundary_margin"))
        self.radius = float(req(cfg.step_mppi.car_radius, "step_mppi.car_radius"))
        self.v_max = float(req(cfg.adapter.speed_cmd_max, "adapter.speed_cmd_max"))
        self.s_max = float(cfg.vehicle.s_max)

    def stage_costs(self, ro: RolloutResult, priv: PrivilegedInfo) -> dict[str, torch.Tensor]:
        """Per-stage terms, each (B, H), evaluated at x_{h+1} and u_h."""
        rl = self.raceline
        x = ro.states[:, 1:]                       # (B, H, 7)
        u = ro.actions                             # (B, H, 2)
        xy = torch.stack([x[..., IX], x[..., IY]], -1)
        idx = rl.nearest_index(xy)
        if self.mode == "time_indexed":
            ref = rl.interpolate(ro.s_ref[:, 1:])
            ex, ey = x[..., IX] - ref["x"], x[..., IY] - ref["y"]
            if "lat" in self.Q:     # split the error in the reference frame: lateral vs along-track lag
                c, s_ = torch.cos(ref["psi"]), torch.sin(ref["psi"])
                e_lon, e_lat = c * ex + s_ * ey, -s_ * ex + c * ey
                pos_err2 = (self.Q["lat"] * e_lat ** 2 + self.Q["lon"] * e_lon ** 2) / self.Q["pos"]
            else:
                pos_err2 = ex ** 2 + ey ** 2
            psi_ref, v_ref = ref["psi"], ref["v"] * self.v_scale
        else:
            _, d = rl.frenet(xy, idx)
            pos_err2 = d ** 2
            psi_ref, v_ref = rl.psi[idx], rl.v[idx] * self.v_scale
        terms = {
            "track_pos": self.Q["pos"] * pos_err2,
            "track_heading": self.Q["heading"] * wrap_angle(x[..., IPSI] - psi_ref) ** 2,
            "track_speed": self.Q["speed"] * (x[..., IV] - v_ref) ** 2,
            "effort_a": self.R["a"] * u[..., 0] ** 2,
            "effort_ddelta": self.R["ddelta"] * u[..., 1] ** 2,
            "pen_boundary": self.pen["boundary"] * rl.boundary_violation(xy, self.margin, idx) ** 2,
            "pen_speed": self.pen["speed"] * (torch.relu(x[..., IV] - self.v_max) ** 2 + torch.relu(-x[..., IV]) ** 2),
            "pen_steer": self.pen["steer"] * torch.relu(x[..., IDELTA].abs() - self.s_max) ** 2,
        }
        if self.pen.get("obstacle", 0.0):
            clear = min_clearance_to_boxes(xy, priv.boxes.unsqueeze(1), priv.box_mask.unsqueeze(1))
            terms["pen_obstacle"] = self.pen["obstacle"] * torch.relu(self.radius - clear) ** 2
        if self.pen.get("obstacle_fp", 0.0):
            c = self.footprint.box_clearance(x, priv.boxes.unsqueeze(1), priv.box_mask.unsqueeze(1))
            terms["pen_obstacle_fp"] = self.pen["obstacle_fp"] * torch.relu(self.obs_margin - c) ** 2
        if self.pen.get("obstacle_soft", 0.0):
            c = self.footprint.box_clearance(x, priv.boxes.unsqueeze(1), priv.box_mask.unsqueeze(1))
            terms["pen_obstacle_soft"] = self.pen["obstacle_soft"] * torch.relu(self.obs_soft_margin - c) ** 2
        if self.pen.get("obstacle_lat", 0.0):
            with torch.no_grad():
                so, do = rl.frenet(priv.boxes[..., :2])                       # (B, O)
            cen = self.footprint.centers(x).mean(-2)                         # (B, H, 2) footprint centre
            sc, dc = rl.frenet(cen)
            ds = torch.remainder(sc.detach().unsqueeze(-1) - so.unsqueeze(1) + rl.length / 2, rl.length) - rl.length / 2
            win = torch.relu(1 - ds.abs() / self.lat_window)       # detached: the push is purely lateral
            over = torch.relu(self.lat_width - (dc.unsqueeze(-1) - do.unsqueeze(1)).abs())
            lat = (win * over ** 2 * priv.box_mask.unsqueeze(1)).sum(-1)
            terms["pen_obstacle_lat"] = self.pen["obstacle_lat"] * lat
        if self.pen.get("wall_fp", 0.0):
            c = self.footprint.wall_clearance(x, self.map_geom)
            terms["pen_wall_fp"] = self.pen["wall_fp"] * torch.relu(self.wall_margin - c) ** 2
        if self.Q.get("progress", 0.0):
            xs = ro.states
            s_all, _ = rl.frenet(xs[..., [IX, IY]])
            ds = torch.remainder(s_all[:, 1:] - s_all[:, :-1] + rl.length / 2, rl.length) - rl.length / 2
            terms["progress"] = -self.Q["progress"] * ds
        return terms

    def __call__(self, ro: RolloutResult, entropy: torch.Tensor, priv: PrivilegedInfo
                 ) -> tuple[torch.Tensor, dict[str, float]]:
        """Scalar loss and logged term means. ``entropy`` is (B, H)."""
        terms = self.stage_costs(ro, priv)
        stage = sum(terms.values())                              # (B, H)
        loss = (stage - self.gamma * entropy).mean()
        logs = {k: float(v.detach().mean()) for k, v in terms.items()}
        logs["entropy"] = float(entropy.detach().mean())
        logs["stage_cost"] = float(stage.detach().mean())
        logs["loss"] = float(loss.detach())
        return loss, logs
