"""Polar-ring path policy.

LiDAR (90 beams) -> 1D CNN -> z
x = [ego vx, vy, ax, ay | last 3 speed/steer commands | k raceline points (x, y, v) in ego frame]
[z, x] -> MLP -> per ring i (i = 1..n): mean and variance of (theta_i, v_i)

Ring i has a fixed radius r_i (exponential spacing, chosen outside the model); the path point on it is
(r_i cos theta_i, r_i sin theta_i) with target speed v_i.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class LidarEncoder(nn.Module):
    def __init__(self, n_beams: int = 90, z_dim: int = 64, max_range: float = 10.0):
        super().__init__()
        self.max_range = max_range
        self.conv = nn.Sequential(
            nn.Conv1d(1, 16, 5, stride=2, padding=2), nn.ReLU(),   # 90 -> 45
            nn.Conv1d(16, 32, 5, stride=2, padding=2), nn.ReLU(),  # 45 -> 23
            nn.Conv1d(32, 32, 3, stride=2, padding=1), nn.ReLU(),  # 23 -> 12
        )
        with torch.no_grad():
            flat = self.conv(torch.zeros(1, 1, n_beams)).numel()
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(flat, z_dim), nn.ReLU())

    def forward(self, scan: torch.Tensor) -> torch.Tensor:
        # scan: (B, n_beams) ranges in metres
        s = scan.clamp(0.0, self.max_range) / self.max_range
        return self.fc(self.conv(s.unsqueeze(1)))


class PolarPathPolicy(nn.Module):
    def __init__(self, n_rings: int, k_raceline: int, n_beams: int = 90, n_hist: int = 3,
                 z_dim: int = 64, hidden: int = 256, theta_max: float = torch.pi / 2, v_max: float = 10.0,
                 log_std_min: float = -5.0, log_std_max: float = 1.0, use_acc: bool = True, use_vel: bool = True):
        super().__init__()
        self.use_acc = use_acc   # False: 가속도 (ax, ay) 입력 안 씀 (예전 체크포인트는 True)
        self.use_vel = use_vel   # False: 속도 (vx, vy) 입력 안 씀
        self.n_rings, self.k_raceline, self.n_hist = n_rings, k_raceline, n_hist
        self.theta_max, self.v_max = theta_max, v_max
        self.log_std_min, self.log_std_max = log_std_min, log_std_max
        self.x_dim = 2 * use_vel + 2 * use_acc + 2 * n_hist + 3 * k_raceline #4 = ego vx, vy, ax, ay (use_acc False 면 2 = vx, vy); 2*n_hist = last n_hist speed/steer commands; 3*k_raceline = k raceline points (x, y, v) in ego frame
        self.encoder = LidarEncoder(n_beams, z_dim)
        self.mlp = nn.Sequential(
            nn.Linear(z_dim + self.x_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.mean_head = nn.Linear(hidden, n_rings * 2)
        self.log_std_head = nn.Linear(hidden, n_rings * 2)

    def build_x(self, ego_vel: torch.Tensor, ego_acc: torch.Tensor, cmd_hist: torch.Tensor,
                raceline: torch.Tensor) -> torch.Tensor:
        # ego_vel, ego_acc: (B, 2) body-frame x/y; cmd_hist: (B, n_hist, 2) (speed, steer), oldest first;
        # raceline: (B, k, 3) (x, y, v) in the ego frame
        parts = ([ego_vel] if self.use_vel else []) + ([ego_acc] if self.use_acc else [])
        return torch.cat(parts + [cmd_hist.flatten(1), raceline.flatten(1)], dim=-1)

    def forward(self, scan: torch.Tensor, x: torch.Tensor):
        """Returns mean, var: (B, n_rings, 2) with [..., 0] = theta (rad), [..., 1] = v (m/s)."""
        h = self.mlp(torch.cat([self.encoder(scan), x], dim=-1))
        raw = self.mean_head(h).view(-1, self.n_rings, 2)
        theta = self.theta_max * torch.tanh(raw[..., 0])
        v = self.v_max * torch.sigmoid(raw[..., 1])
        mean = torch.stack([theta, v], dim=-1)
        log_std = self.log_std_head(h).view(-1, self.n_rings, 2).clamp(self.log_std_min, self.log_std_max)
        var = torch.exp(2.0 * log_std)
        return mean, var
