"""극좌표 링 경로 모델.

라이다 90 빔 → 1D CNN → z
x = [최근 명령 3 개 (속도, 조향) | 차 기준 레이스라인 k 점 (x, y, v)]
[z, x] → MLP → 링 i 마다 (θ_i, v_i) 의 평균·분산

링 i 의 반지름 r_i 는 고정 (지수 간격, 모델 밖에서 정함). 경로 점 = (r_i cos θ_i, r_i sin θ_i), 목표 속도 v_i.
"""

import torch
import torch.nn as nn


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
        # scan: (B, n_beams) 거리 [m]
        s = scan.clamp(0.0, self.max_range) / self.max_range
        return self.fc(self.conv(s.unsqueeze(1)))


class PolarPathPolicy(nn.Module):
    def __init__(self, n_rings: int, k_raceline: int, n_beams: int = 90, n_hist: int = 3,
                 z_dim: int = 64, hidden: int = 256, theta_max: float = torch.pi / 2, v_max: float = 10.0,
                 log_std_min: float = -5.0, log_std_max: float = 1.0):
        super().__init__()
        self.n_rings, self.k_raceline, self.n_hist = n_rings, k_raceline, n_hist
        self.theta_max, self.v_max = theta_max, v_max
        self.log_std_min, self.log_std_max = log_std_min, log_std_max
        self.x_dim = 2 * n_hist + 3 * k_raceline
        self.encoder = LidarEncoder(n_beams, z_dim)
        self.mlp = nn.Sequential(
            nn.Linear(z_dim + self.x_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.mean_head = nn.Linear(hidden, n_rings * 2)
        self.log_std_head = nn.Linear(hidden, n_rings * 2)

    def build_x(self, cmd_hist: torch.Tensor, raceline: torch.Tensor) -> torch.Tensor:
        """cmd_hist (B, n_hist, 2) (속도, 조향) 오래된 것부터, raceline (B, k, 3) — 둘 다 정규화된 값."""
        return torch.cat([cmd_hist.flatten(1), raceline.flatten(1)], dim=-1)

    def forward(self, scan: torch.Tensor, x: torch.Tensor):
        """→ mean, var (B, n_rings, 2): [..., 0] = θ [rad] (|θ| < theta_max), [..., 1] = v [m/s] (0 ~ v_max)."""
        h = self.mlp(torch.cat([self.encoder(scan), x], dim=-1))
        raw = self.mean_head(h).view(-1, self.n_rings, 2)
        theta = self.theta_max * torch.tanh(raw[..., 0])
        v = self.v_max * torch.sigmoid(raw[..., 1])
        mean = torch.stack([theta, v], dim=-1)
        log_std = self.log_std_head(h).view(-1, self.n_rings, 2).clamp(self.log_std_min, self.log_std_max)
        var = torch.exp(2.0 * log_std)
        return mean, var
