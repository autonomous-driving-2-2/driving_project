"""Policy observation assembly — one code path for runtime and training rollouts.

Fields (user Q9/Q10 + kickoff):
    lidar        90-beam pooled scan (fixed during a training rollout, Q8)
    reference    raceline points ahead in the vehicle frame (Q10); count/spacing/fields
                 are config (UNRESOLVED upstream)
    state        [v, x, y, imu_ax, imu_ay, imu_yaw_rate]  (Q9)
    cmd_history  last L=3 Gym commands [steer_cmd, speed_cmd]   (Q9)

IMU synthesis follows mk_1: body-frame velocity ``[v cos(beta), v sin(beta)]``,
acceleration by backward difference (here over one control step, so training and
runtime use the identical definition), yaw rate from the state. At runtime these
are computed from Gym's internal state the way a simulated IMU would measure them.

Everything is differentiable in the state, so in a training rollout gradients reach
the policy input through x, y, v, IMU, reference points and command history (not
through LiDAR).
"""

from __future__ import annotations

import torch

from step_mppi.config import req
from step_mppi.dynamics.single_track import IBETA, IPSI, IPSIDOT, IV, IX, IY
from step_mppi.track.track import Raceline, to_vehicle_frame, wrap_angle
from step_mppi.types import PolicyObservation

REF_FIELDS = ("x", "y", "cos_dpsi", "sin_dpsi", "v_ref")
STATE_FIELDS = ("v", "x", "y", "imu_ax", "imu_ay", "imu_yaw_rate")


def body_velocity(x: torch.Tensor) -> torch.Tensor:
    """(..., 7) -> (..., 2) body-frame velocity [v cos(beta), v sin(beta)]."""
    v, b = x[..., IV], x[..., IBETA]
    return torch.stack([v * torch.cos(b), v * torch.sin(b)], -1)


class ObservationBuilder:
    def __init__(self, cfg, raceline: Raceline):
        oc = cfg.observation
        self.raceline = raceline
        self.dt = req(cfg.sim.control_dt, "sim.control_dt")
        self.n_ref = req(oc.reference.num_points, "observation.reference.num_points")
        self.spacing = req(oc.reference.spacing_m, "observation.reference.spacing_m")
        self.ref_fields = list(req(oc.reference.fields, "observation.reference.fields"))
        self.state_fields = list(req(oc.state.fields, "observation.state.fields"))
        self.hist_len = req(oc.command_history.length, "observation.command_history.length")
        self.norm = req(oc.normalization, "observation.normalization")
        for f in self.ref_fields:
            if f not in REF_FIELDS:
                raise ValueError(f"unknown reference field {f}")
        for f in self.state_fields:
            if f not in STATE_FIELDS:
                raise ValueError(f"unknown state field {f}")

    # ------------------------------------------------------------------ sizes
    @property
    def ref_dim(self) -> int:
        return self.n_ref * len(self.ref_fields)

    @property
    def aux_dim(self) -> int:
        return self.ref_dim + len(self.state_fields) + 2 * self.hist_len

    # ------------------------------------------------------------------ build
    def build(self, x: torch.Tensor, prev_body_vel: torch.Tensor, cmd_history: torch.Tensor,
              lidar: torch.Tensor, v_ref_scale: float) -> PolicyObservation:
        """Assemble the observation for states ``x`` (B, 7).

        Args:
            prev_body_vel: (B, 2) body velocity one control step earlier (IMU difference).
            cmd_history: (B, L, 2) physical units, oldest first.
            lidar: (B, 90) normalised.
            v_ref_scale: fraction of the raceline speed profile used for ``v_ref``.
        """
        n = self.norm
        px, py, psi = x[..., IX], x[..., IY], x[..., IPSI]
        xy = torch.stack([px, py], -1)
        ahead = self.raceline.points_ahead(xy, self.n_ref, self.spacing)
        rx, ry = to_vehicle_frame(ahead["x"], ahead["y"], px, py, psi)
        dpsi = wrap_angle(ahead["psi"] - psi.unsqueeze(-1))
        ref_all = {"x": rx / n["ref_xy"], "y": ry / n["ref_xy"], "cos_dpsi": torch.cos(dpsi),
                   "sin_dpsi": torch.sin(dpsi), "v_ref": ahead["v"] * v_ref_scale / n["ref_v"]}
        reference = torch.stack([ref_all[f] for f in self.ref_fields], -1)        # (B, NR, FR)

        bv = body_velocity(x)
        acc = (bv - prev_body_vel) / self.dt
        st_all = {"v": x[..., IV] / n["v"], "x": px / n["x"], "y": py / n["y"],
                  "imu_ax": acc[..., 0] / n["imu_ax"], "imu_ay": acc[..., 1] / n["imu_ay"],
                  "imu_yaw_rate": x[..., IPSIDOT] / n["imu_yaw_rate"]}
        state = torch.stack([st_all[f] for f in self.state_fields], -1)            # (B, FS)

        hist = torch.stack([cmd_history[..., 0] / n["steer_cmd"], cmd_history[..., 1] / n["speed_cmd"]], -1)
        return PolicyObservation(lidar=lidar, reference=reference, state=state, cmd_history=hist)


def push_command(cmd_history: torch.Tensor, cmd: torch.Tensor) -> torch.Tensor:
    """Append ``cmd`` (B, 2) to the history (B, L, 2), dropping the oldest. Differentiable."""
    return torch.cat([cmd_history[:, 1:], cmd.unsqueeze(1)], 1)
