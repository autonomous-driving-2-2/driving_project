"""[PAPER] Differentiable H-step closed-loop rollout used for training.

For h = 0..H-1 (paper eq. l2o-mppi b-d):
    obs_h   = builder(x_h, ...)                 policy observation at the *predicted* state
    z_h     = pi_theta(obs_h)                   sampling distribution
    u_h     = MPPI(z_h, s^(1:K); phi, lambda)   single-step MPPI (K candidates, 1-step lookahead)
    x_{h+1} = f(x_h, u_h)                       propagate with the weighted action
Then the caller evaluates the long-horizon objective on the whole trajectory and calls
``backward()`` once: gradients flow through every MPPI layer, the dynamics, and the
state-dependent observation terms to theta, phi and lambda.

Not differentiable / held fixed (by decision): the LiDAR scan (captured at x0, Q8), the
nearest-raceline index choice, and the time-indexed reference arc lengths.

``observation.lidar.source == "reprojected"`` (2026-10-22): instead of the frozen scan, the
policy LiDAR at every predicted state is rebuilt from a map ray cast plus the obstacle
points detected at x0 (see observation/obstacle_points.py); still no gradient through it.
"""

from __future__ import annotations

import torch

from step_mppi.config import req
from step_mppi.dynamics.single_track import IV
from step_mppi.observation.builder import body_velocity, push_command
from step_mppi.policy.sampling import gaussian_entropy
from step_mppi.training.objective import time_indexed_reference_s
from step_mppi.types import CostContext, RolloutResult, TrainingBatch


def rollout(system, batch: TrainingBatch, horizon: int, num_samples: int, v_scale: float,
            generator: torch.Generator | None = None) -> tuple[RolloutResult, torch.Tensor]:
    """Unroll the Step-MPPI closed loop. Returns the rollout and entropies (B, H)."""
    x = batch.x0
    hist = batch.cmd_history0
    prev_bv = batch.body_vel0
    ctx = CostContext(lidar_points=batch.lidar_points, lidar_mask=batch.lidar_mask, v_ref_scale=v_scale,
                      obstacle_points=batch.obstacle_points, obstacle_mask=batch.obstacle_mask)
    ol = system.obstacle_lidar if system.reprojected else None
    states, actions, means, stds, cmds, ents = [x], [], [], [], [], []
    for _ in range(horizon):
        lidar = batch.lidar if ol is None else ol.view(x.detach(), batch.obstacle_points, batch.obstacle_mask)
        obs = system.builder.build(x, prev_bv, hist, lidar, v_scale)
        dist = system.policy(obs)
        out = system.mppi(x, dist, ctx, num_samples, generator, hist[:, -1])
        u = out.action
        cmd = system.adapter.to_gym(u, x[..., IV], hist[:, -1])
        x_next = system.model(x, u, hist[:, -1])
        prev_bv, hist, x = body_velocity(x), push_command(hist, cmd), x_next
        states.append(x); actions.append(u); means.append(dist.mean); stds.append(dist.std)
        cmds.append(cmd); ents.append(gaussian_entropy(dist))
    s_ref = time_indexed_reference_s(system.raceline, batch.s0, horizon,
                                     req(system.cfg.sim.control_dt, "sim.control_dt"), v_scale)
    ro = RolloutResult(states=torch.stack(states, 1), actions=torch.stack(actions, 1),
                       means=torch.stack(means, 1), stds=torch.stack(stds, 1),
                       commands=torch.stack(cmds, 1), s_ref=s_ref)
    return ro, torch.stack(ents, 1)
