"""[PAPER][USER] Differentiable single-track (ST) vehicle model in PyTorch.

A line-by-line port of the installed Gym's ``f110_gym/envs/dynamic_models.py``
(``vehicle_dynamics_st`` / ``vehicle_dynamics_ks`` / ``steering_constraint`` /
``accl_constraints``) so that candidate prediction and training rollouts use the
same continuous-time model as the simulator (user decision Q7).

State order follows Gym, **not** the paper's listing:
    x = [px, py, delta, v, psi, psi_dot, beta]     shape (..., 7)
Control input to the ODE (Gym order):
    u_ode = [steer_velocity, accel]                shape (..., 2)
The policy/MPPI action is the paper's u = [a, d_delta]; :func:`action_to_ode_input`
swaps the order.

Branches (``if`` in Gym) become ``torch.where``. Every branch is evaluated, so the
dynamic branch uses a safe speed where the kinematic branch is selected to keep
gradients finite. Saturated constraints have zero gradient, exactly like the
piecewise definition. Yaw is *not* wrapped here (Gym wraps to [0, 2pi) after each
step); angle errors are wrapped where they are compared.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

G = 9.81

IX, IY, IDELTA, IV, IPSI, IPSIDOT, IBETA = range(7)
STATE_DIM = 7
ACTION_DIM = 2  # [a, d_delta]


@dataclass(frozen=True)
class VehicleParams:
    """Gym vehicle parameters (see ``configs/default.yaml: vehicle``)."""

    mu: float
    C_Sf: float
    C_Sr: float
    lf: float
    lr: float
    h: float
    m: float
    I: float
    s_min: float
    s_max: float
    sv_min: float
    sv_max: float
    v_switch: float
    a_max: float
    v_min: float
    v_max: float
    width: float
    length: float
    kinematic_switch_speed: float = 0.5

    @classmethod
    def from_config(cls, vehicle_cfg) -> "VehicleParams":
        import dataclasses as _dc

        return cls(**{f.name: getattr(vehicle_cfg, f.name) for f in _dc.fields(cls)})


def steering_constraint(delta: torch.Tensor, sv: torch.Tensor, p: VehicleParams) -> torch.Tensor:
    """Gym ``steering_constraint``: stop at the steering limits, clip the rate."""
    at_limit = ((delta <= p.s_min) & (sv <= 0)) | ((delta >= p.s_max) & (sv >= 0))
    return torch.where(at_limit, torch.zeros_like(sv), sv.clamp(p.sv_min, p.sv_max))


def accl_constraints(v: torch.Tensor, a: torch.Tensor, p: VehicleParams) -> torch.Tensor:
    """Gym ``accl_constraints``: power limit above ``v_switch``, stop at the speed limits."""
    v_safe = torch.where(v > p.v_switch, v, torch.full_like(v, p.v_switch))
    pos_limit = torch.where(v > p.v_switch, p.a_max * p.v_switch / v_safe, torch.full_like(v, p.a_max))
    at_limit = ((v <= p.v_min) & (a <= 0)) | ((v >= p.v_max) & (a >= 0))
    clipped = torch.minimum(torch.maximum(a, torch.full_like(a, -p.a_max)), pos_limit)
    return torch.where(at_limit, torch.zeros_like(a), clipped)


def st_dynamics(x: torch.Tensor, u_ode: torch.Tensor, p: VehicleParams) -> torch.Tensor:
    """Right-hand side ``dx/dt`` of Gym's ``vehicle_dynamics_st``.

    Args:
        x: (..., 7) state.
        u_ode: (..., 2) ``[steer_velocity, accel]`` before constraints.
    Returns:
        (..., 7) time derivative.
    """
    delta, v, psi, psi_dot, beta = x[..., IDELTA], x[..., IV], x[..., IPSI], x[..., IPSIDOT], x[..., IBETA]
    sv = steering_constraint(delta, u_ode[..., 0], p)
    a = accl_constraints(v, u_ode[..., 1], p)
    lwb = p.lf + p.lr

    # kinematic branch (|v| < switch speed)
    f_ks = torch.stack([
        v * torch.cos(psi),
        v * torch.sin(psi),
        sv,
        a,
        v / lwb * torch.tan(delta),
        a / lwb * torch.tan(delta) + v / (lwb * torch.cos(delta) ** 2) * sv,
        torch.zeros_like(v),
    ], dim=-1)

    # dynamic branch, with a safe speed where it is not selected
    kin = v.abs() < p.kinematic_switch_speed
    vs = torch.where(kin, torch.ones_like(v), v)
    mu, m, I, lf, lr, h, C_Sf, C_Sr = p.mu, p.m, p.I, p.lf, p.lr, p.h, p.C_Sf, p.C_Sr
    front = G * lr - a * h   # Gym: (g*lr - u[1]*h)
    rear = G * lf + a * h    # Gym: (g*lf + u[1]*h)
    g_lr = front
    f_st = torch.stack([
        vs * torch.cos(beta + psi),
        vs * torch.sin(beta + psi),
        sv,
        a,
        psi_dot,
        -mu * m / (vs * I * (lr + lf)) * (lf ** 2 * C_Sf * g_lr + lr ** 2 * C_Sr * rear) * psi_dot
        + mu * m / (I * (lr + lf)) * (lr * C_Sr * rear - lf * C_Sf * front) * beta
        + mu * m / (I * (lr + lf)) * lf * C_Sf * front * delta,
        (mu / (vs ** 2 * (lr + lf)) * (C_Sr * rear * lr - C_Sf * front * lf) - 1) * psi_dot
        - mu / (vs * (lr + lf)) * (C_Sr * rear + C_Sf * front) * beta
        + mu / (vs * (lr + lf)) * (C_Sf * front) * delta,
    ], dim=-1)
    return torch.where(kin.unsqueeze(-1), f_ks, f_st)


def action_to_ode_input(u: torch.Tensor) -> torch.Tensor:
    """Paper action ``[a, d_delta]`` -> Gym ODE input ``[steer_velocity, accel]``."""
    return torch.stack([u[..., 1], u[..., 0]], dim=-1)
