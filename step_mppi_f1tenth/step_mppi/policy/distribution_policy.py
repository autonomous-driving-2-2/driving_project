"""Neural distribution policy  z_h = pi_theta(observation)   [PAPER, with EXTENSION inputs].

Paper: shared MLP backbone, two heads (mean, Cholesky entries); bounded mean via tanh;
covariance parameters through softplus with clamping. The paper's input is
(x_h, r_{h+1}, xi_h); ours is the agreed observation (LiDAR CNN features + reference
points + state/IMU + command history) — an extension.

Distribution: diagonal Gaussian (user decision; simplification of the paper's full
Cholesky factor).
    mean = mid + half * tanh(raw)                 inside [action_min, action_max]
    std  = clamp(softplus(raw) + std_min, std_min, std_max)
Only the diagonal is passed through softplus. A future full-covariance head must keep
the strictly-lower entries unconstrained (or bounded) and apply softplus only to the
diagonal — never elementwise to the whole factor.
"""

from __future__ import annotations

import torch
from torch import nn

from step_mppi.config import req
from step_mppi.policy.lidar_encoder import LidarEncoder1D
from step_mppi.types import DistParams, PolicyObservation

_ACT = {"relu": nn.ReLU, "gelu": nn.GELU, "tanh": nn.Tanh, "silu": nn.SiLU}


class DistributionPolicy(nn.Module):
    def __init__(self, encoder: LidarEncoder1D, aux_dim: int, hidden_dim: int, num_layers: int,
                 activation: str, action_low: list[float], action_high: list[float],
                 std_min: float, std_max: float):
        super().__init__()
        self.encoder = encoder
        act = _ACT[activation]
        layers, d = [], encoder.feature_dim + aux_dim
        for _ in range(num_layers):
            layers += [nn.Linear(d, hidden_dim), act()]
            d = hidden_dim
        self.backbone = nn.Sequential(*layers)
        self.mean_head = nn.Linear(d, 2)
        self.std_head = nn.Linear(d, 2)
        lo, hi = torch.tensor(action_low), torch.tensor(action_high)
        self.register_buffer("act_mid", (hi + lo) / 2)
        self.register_buffer("act_half", (hi - lo) / 2)
        self.std_min, self.std_max = std_min, std_max

    def forward(self, obs: PolicyObservation) -> DistParams:
        h = self.backbone(torch.cat([self.encoder(obs.lidar), obs.aux_vector()], -1))
        mean = self.act_mid + self.act_half * torch.tanh(self.mean_head(h))
        std = torch.clamp(nn.functional.softplus(self.std_head(h)) + self.std_min, self.std_min, self.std_max)
        return DistParams(mean=mean, std=std)

    @classmethod
    def from_config(cls, cfg, aux_dim: int, in_channels: int = 1) -> "DistributionPolicy":
        if req(cfg.policy.distribution, "policy.distribution") != "diag_gaussian":
            raise NotImplementedError("only the agreed diagonal Gaussian is implemented")
        m = cfg.policy.mlp
        lo, hi = cfg.action.bounds()
        return cls(LidarEncoder1D.from_config(cfg, in_channels), aux_dim,
                   hidden_dim=req(m.hidden_dim, "policy.mlp.hidden_dim"),
                   num_layers=req(m.num_layers, "policy.mlp.num_layers"),
                   activation=req(m.activation, "policy.mlp.activation"),
                   action_low=lo, action_high=hi,
                   std_min=req(cfg.policy.std_min, "policy.std_min"),
                   std_max=req(cfg.policy.std_max, "policy.std_max"))
