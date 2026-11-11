"""[USER] Discretisation: RK4 at the physics step, held input over one control step.

One control step (0.05 s) = ``substeps`` (5) RK4 steps of ``physics_dt`` (0.01 s)
with the same input, matching how Gym is stepped between policy calls (Q7).
Gym's RK4 (``RaceCar.update_pose``) evaluates the constrained ST RHS at the four
stage states with a fixed ``(sv, accl)``; :func:`rk4_step` does the same.

Actuator (``model.actuator``):
    "direct"   the paper action [a, d_delta] drives the ODE directly (original build)
    "gym_pid"  the action goes through the adapter to Gym's (steer, speed) command and then
               through a torch copy of Gym's actuator chain, so the prediction matches Gym:
               2-physics-step steering delay, Gym ``pid`` speed gains (kp = 10 a_max / v_max
               accelerating, 10 a_max / -v_min braking), and steering that moves toward the
               target at up to sv_max. Gym's steering is bang-bang (sign(err) * sv_max); the
               model uses clamp(err / dt, +-sv_max), which reaches the same target without
               Gym's +-sv_max*dt chatter and keeps a gradient.
"""

from __future__ import annotations

import torch

from step_mppi.dynamics.single_track import IDELTA, IV, VehicleParams, action_to_ode_input, st_dynamics


def rk4_step(x: torch.Tensor, u_ode: torch.Tensor, p: VehicleParams, dt: float) -> torch.Tensor:
    """One RK4 step of the ST model. Shapes: x (..., 7), u_ode (..., 2) -> (..., 7)."""
    k1 = st_dynamics(x, u_ode, p)
    k2 = st_dynamics(x + dt * k1 / 2, u_ode, p)
    k3 = st_dynamics(x + dt * k2 / 2, u_ode, p)
    k4 = st_dynamics(x + dt * k3, u_ode, p)
    return x + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6


def gym_pid_accel(v_cmd: torch.Tensor, v: torch.Tensor, a_max: float, v_max: float, v_min: float) -> torch.Tensor:
    """Gym ``pid`` longitudinal part."""
    diff = v_cmd - v
    fwd = torch.where(diff > 0, 10.0 * a_max / v_max, 10.0 * a_max / (-v_min))
    bwd = torch.where(diff > 0, 2.0 * a_max / v_max, 2.0 * a_max / (-v_min))
    return torch.where(v > 0, fwd, bwd) * diff


def enable_compile() -> None:
    """torch.compile the RK4 step (module-level, used by every ControlStepModel). The inductor C++
    backend needs C++20; the system g++ 9 lacks it, so g++-11 is used when present."""
    import shutil

    import torch._inductor.config as ind

    global rk4_step
    if getattr(rk4_step, "_compiled", False):
        return
    if shutil.which("g++-11"):
        ind.cpp.cxx = (None, "g++-11")
    rk4_step = torch.compile(rk4_step, dynamic=True)
    rk4_step._compiled = True


class ControlStepModel:
    """``x_{t+1} = f(x_t, u_t)`` for one control step, differentiable in ``x`` and ``u``.

    Args:
        params: vehicle parameters used by the ODE.
        physics_dt: RK4 step (s).
        substeps: RK4 steps per control step.
        actuator: "direct" | "gym_pid".
        adapter: :class:`ActionAdapter` (gym_pid only).
        pid_params: Gym's (a_max, v_max, v_min) for the PID gains (gym_pid only).
        steer_delay: Gym steering buffer length in physics steps (gym_pid only).
    """

    def __init__(self, params: VehicleParams, physics_dt: float, substeps: int, actuator: str = "direct",
                 adapter=None, pid_params: tuple[float, float, float] | None = None, steer_delay: int = 2):
        if actuator not in ("direct", "gym_pid"):
            raise ValueError(f"model.actuator must be direct|gym_pid, got {actuator}")
        self.params = params
        self.physics_dt = physics_dt
        self.substeps = substeps
        self.actuator = actuator
        self.adapter = adapter
        self.pid_params = pid_params
        self.steer_delay = steer_delay

    def __call__(self, x: torch.Tensor, u: torch.Tensor, prev_cmd: torch.Tensor | None = None) -> torch.Tensor:
        """Args: x (..., 7), u (..., 2) paper action ``[a, d_delta]``, prev_cmd (..., 2) last Gym
        command [steer, speed] (gym_pid only). Returns (..., 7)."""
        if self.actuator == "direct":
            u_ode = action_to_ode_input(u)
            for _ in range(self.substeps):
                x = rk4_step(x, u_ode, self.params, self.physics_dt)
            return x
        cmd = self.adapter.to_gym(u, x[..., IV], prev_cmd)
        a_max, v_max, v_min = self.pid_params
        p, dt = self.params, self.physics_dt
        for j in range(self.substeps):
            steer_t = prev_cmd[..., 0] if j < self.steer_delay else cmd[..., 0]
            sv = ((steer_t - x[..., IDELTA]) / dt).clamp(p.sv_min, p.sv_max)
            acc = gym_pid_accel(cmd[..., 1], x[..., IV], a_max, v_max, v_min)
            x = rk4_step(x, torch.stack([sv, acc], -1), p, dt)
        return x
