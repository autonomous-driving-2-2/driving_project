"""Shared data types and tensor shape contracts.

Notation: B = batch, K = MPPI samples, H = training horizon, NR = reference points,
FR = reference fields, FS = state fields, L = command-history length, P = LiDAR points,
O = obstacles.

Information boundary
    PolicyObservation  — what the policy may see at runtime (LiDAR, map-derived
                         reference, onboard state/IMU, own command history).
    CostContext        — what the online single-step cost may use (map, LiDAR points,
                         current state estimate). Runtime-legal.
    PrivilegedInfo     — simulator ground truth (true state, obstacle boxes). Training
                         objective and evaluation only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import torch


@dataclass
class PolicyObservation:
    """Runtime policy input.

    lidar:       (B, 90)      normalised min-pooled ranges in [0, 1]
    reference:   (B, NR, FR)  raceline points ahead, vehicle frame, normalised
    state:       (B, FS)      [v, x, y, imu_ax, imu_ay, imu_yaw_rate] normalised
    cmd_history: (B, L, 2)    last L Gym commands [steer_cmd, speed_cmd], oldest first, normalised
    """

    lidar: torch.Tensor
    reference: torch.Tensor
    state: torch.Tensor
    cmd_history: torch.Tensor

    def aux_vector(self) -> torch.Tensor:
        """Everything except LiDAR, flattened: (B, NR*FR + FS + 2L)."""
        B = self.state.shape[0]
        return torch.cat([self.reference.reshape(B, -1), self.state, self.cmd_history.reshape(B, -1)], -1)


@dataclass
class DistParams:
    """Sampling distribution z = (mu, L) of the current action (paper's z_h).

    mean: (B, 2)  in action units [a, d_delta]
    std:  (B, 2)  diagonal of L (user decision: diagonal Gaussian). A full Cholesky
          factor would replace this by ``scale_tril`` (B, 2, 2) with a positive diagonal.
    """

    mean: torch.Tensor
    std: torch.Tensor

    @property
    def scale_tril(self) -> torch.Tensor:
        return torch.diag_embed(self.std)


@dataclass
class CostContext:
    """Inputs of the single-step cost besides the candidate (runtime-legal).

    lidar_points: (B, P, 2) world-frame LiDAR returns (from the latest real scan)
    lidar_mask:   (B, P)    valid returns
    v_ref_scale:  float     fraction of the raceline speed used as target speed
    boxes/box_mask: privileged obstacle boxes, only set when
                  ``step_mppi.clearance_source == "privileged"`` (an explicit, non-default
                  option that breaks the runtime/privileged separation)
    """

    lidar_points: Optional[torch.Tensor] = None
    lidar_mask: Optional[torch.Tensor] = None
    v_ref_scale: float = 1.0
    obstacle_points: Optional[torch.Tensor] = None   # (B, P, 2) detected obstacle points (world)
    obstacle_mask: Optional[torch.Tensor] = None     # (B, P)
    boxes: Optional[torch.Tensor] = None
    box_mask: Optional[torch.Tensor] = None


@dataclass
class StepMPPIOutput:
    """One Step-MPPI update.

    action:      (B, 2)     weighted action u^mppi = sum_k w_k u_k
    samples:     (B, K, 2)  candidates u_k = mu + L eps_k
    costs:       (B, K)     learned single-step costs s_k
    weights:     (B, K)     softmax(-s/lambda)
    next_states: (B, K, 7)  one-step predictions f(x, u_k)
    """

    action: torch.Tensor
    samples: torch.Tensor
    costs: torch.Tensor
    weights: torch.Tensor
    next_states: torch.Tensor


@dataclass
class ControlOutput:
    """What the online controller returns each control step.

    action:      (2,) paper action [a, d_delta]
    gym_action:  (2,) Gym command [steer_cmd, speed_cmd] after the adapter
    planned_trajectory: reserved for the future "trajectory for a tracking controller"
                 extension (agreed to keep the interface open); always None for now.
    """

    action: torch.Tensor
    gym_action: torch.Tensor
    dist: DistParams
    mppi: StepMPPIOutput
    planned_trajectory: Optional[torch.Tensor] = None


@dataclass
class PrivilegedInfo:
    """Ground truth used by the training objective and evaluation only.

    boxes:    (B, O, 5)  (x, y, theta, length, width)
    box_mask: (B, O)
    """

    boxes: torch.Tensor
    box_mask: torch.Tensor


@dataclass
class TrainingBatch:
    """Initial conditions of B training instances (paper: {x0, r, xi}_i).

    x0:            (B, 7)     initial state (Gym order)
    lidar:         (B, 90)    policy LiDAR captured once at x0 and reused for the whole
                              rollout (user decision Q8)
    lidar_points:  (B, P, 2)  world-frame points of that scan; lidar_mask (B, P)
    cmd_history0:  (B, L, 2)  command history at t=0 (physical units)
    body_vel0:     (B, 2)     body-frame velocity one control step before t=0 (for IMU)
    s0:            (B,)       raceline arc length of the time-indexed reference at t=0
    privileged:    obstacle boxes
    obstacle_points/mask: (B, P, 2)/(B, P) obstacle points detected in that scan (world frame)
    """

    x0: torch.Tensor
    lidar: torch.Tensor
    lidar_points: torch.Tensor
    lidar_mask: torch.Tensor
    cmd_history0: torch.Tensor
    body_vel0: torch.Tensor
    s0: torch.Tensor
    privileged: PrivilegedInfo
    obstacle_points: Optional[torch.Tensor] = None
    obstacle_mask: Optional[torch.Tensor] = None

    def to(self, device) -> "TrainingBatch":
        mv = lambda t: None if t is None else t.to(device)  # noqa: E731
        return TrainingBatch(mv(self.x0), mv(self.lidar), mv(self.lidar_points), mv(self.lidar_mask),
                             mv(self.cmd_history0), mv(self.body_vel0), mv(self.s0),
                             PrivilegedInfo(mv(self.privileged.boxes), mv(self.privileged.box_mask)),
                             mv(self.obstacle_points), mv(self.obstacle_mask))


@dataclass
class RolloutResult:
    """Differentiable H-step closed-loop rollout.

    states:   (B, H+1, 7)
    actions:  (B, H, 2)   weighted actions actually applied
    means/stds: (B, H, 2) policy distribution along the rollout
    commands: (B, H, 2)   Gym commands implied by the adapter (diagnostics)
    s_ref:    (B, H+1)    arc length of the time-indexed reference
    """

    states: torch.Tensor
    actions: torch.Tensor
    means: torch.Tensor
    stds: torch.Tensor
    commands: torch.Tensor
    s_ref: torch.Tensor
    diagnostics: dict = field(default_factory=dict)
