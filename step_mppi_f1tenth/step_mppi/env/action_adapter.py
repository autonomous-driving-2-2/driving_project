"""[USER Q6 (b)] Paper action -> Gym command.

The paper's action is ``u = [a, d_delta]``. The installed Gym only accepts
``[steer_target, speed_target]`` and runs its own PID (bang-bang steering at
``sv_max``, proportional speed) plus a 2-step steering delay. The agreed adapter
integrates ``u`` over one control step:

    steer_cmd = clip(steer_cmd_prev + d_delta * dt, s_min, s_max)
    speed_cmd = clip(base + a * dt, speed_cmd_min, speed_cmd_max)
        base = measured speed v      (speed_integration_base = "measured")
             = previous speed_cmd    (speed_integration_base = "command")
    "pid_inverse" (2026-10-22): speed_cmd = clip(v + a / kp(a)) with Gym's PID gains
        kp = 10 a_max / v_max (a >= 0) or 10 a_max / -v_min (a < 0), so Gym's PID starts the
        control step with exactly the requested acceleration (with "measured", Gym realised
        only kp*dt = 24 % of a when accelerating).

Known mismatch (documented, not hidden): the differentiable model applies ``u``
directly to the ST dynamics, while Gym realises the targets through its PID and the
steering delay. Steering is integrated from the previous command because the
steering angle is not part of the Gym observation.

Works on tensors (training rollout, differentiable) and on NumPy/float (runtime).
"""

from __future__ import annotations

import torch

from step_mppi.config import req


class ActionAdapter:
    def __init__(self, cfg):
        self.dt = req(cfg.sim.control_dt, "sim.control_dt")
        self.s_min = req(cfg.vehicle.s_min, "vehicle.s_min")
        self.s_max = req(cfg.vehicle.s_max, "vehicle.s_max")
        self.base = req(cfg.adapter.speed_integration_base, "adapter.speed_integration_base")
        if self.base not in ("measured", "command", "pid_inverse"):
            raise ValueError(f"adapter.speed_integration_base must be measured|command|pid_inverse, got {self.base}")
        v = cfg.vehicle
        self.kp_up = 10.0 * float(v.a_max) / float(v.v_max)
        self.kp_dn = 10.0 * float(v.a_max) / (-float(v.v_min))
        self.v_lo = req(cfg.adapter.speed_cmd_min, "adapter.speed_cmd_min")
        self.v_hi = req(cfg.adapter.speed_cmd_max, "adapter.speed_cmd_max")

    def to_gym(self, u: torch.Tensor, v_measured: torch.Tensor,
               prev_cmd: torch.Tensor) -> torch.Tensor:
        """Map ``u`` (..., 2) = [a, d_delta] to Gym command (..., 2) = [steer_cmd, speed_cmd].

        Args:
            u: paper action.
            v_measured: (...) current speed.
            prev_cmd: (..., 2) previous [steer_cmd, speed_cmd].
        """
        steer = torch.clamp(prev_cmd[..., 0] + u[..., 1] * self.dt, self.s_min, self.s_max)
        if self.base == "pid_inverse":
            a = u[..., 0]
            speed = torch.clamp(v_measured + a / torch.where(a >= 0, self.kp_up, self.kp_dn), self.v_lo, self.v_hi)
        else:
            base = v_measured if self.base == "measured" else prev_cmd[..., 1]
            speed = torch.clamp(base + u[..., 0] * self.dt, self.v_lo, self.v_hi)
        return torch.stack([steer, speed], -1)
