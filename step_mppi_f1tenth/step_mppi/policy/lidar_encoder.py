"""[EXTENSION] 1D CNN encoder for the 90-beam scan (agreed architecture, sizes UNRESOLVED).

Structure follows mk_1's ``LidarEncoder1D`` (Conv1d stack + ReLU -> flatten -> Linear),
scaled down for 90 inputs. Channel/kernel/stride/feature sizes come from config.
"""

from __future__ import annotations

import torch
from torch import nn

from step_mppi.config import req


class LidarEncoder1D(nn.Module):
    """(B, beams) or (B, in_channels, beams) -> (B, feature_dim)."""

    def __init__(self, beams: int, channels: list[int], kernel_sizes: list[int], strides: list[int],
                 feature_dim: int, in_channels: int = 1):
        super().__init__()
        if not (len(channels) == len(kernel_sizes) == len(strides)):
            raise ValueError("channels, kernel_sizes and strides must have equal length")
        layers, c_in, n = [], in_channels, beams
        for c, k, s in zip(channels, kernel_sizes, strides):
            layers += [nn.Conv1d(c_in, c, kernel_size=k, stride=s), nn.ReLU()]
            c_in, n = c, (n - k) // s + 1
            if n < 1:
                raise ValueError("conv stack reduces the scan to zero length")
        self.conv = nn.Sequential(*layers)
        self.fc = nn.Sequential(nn.Linear(c_in * n, feature_dim), nn.ReLU())
        self.feature_dim = feature_dim

    def forward(self, lidar: torch.Tensor) -> torch.Tensor:
        if lidar.dim() == 2:
            lidar = lidar.unsqueeze(1)
        return self.fc(self.conv(lidar).flatten(1))

    @classmethod
    def from_config(cls, cfg, in_channels: int = 1) -> "LidarEncoder1D":
        e = cfg.policy.lidar_encoder
        return cls(beams=req(cfg.observation.lidar.beams, "observation.lidar.beams"),
                   channels=req(e.channels, "policy.lidar_encoder.channels"),
                   kernel_sizes=req(e.kernel_sizes, "policy.lidar_encoder.kernel_sizes"),
                   strides=req(e.strides, "policy.lidar_encoder.strides"),
                   feature_dim=req(e.feature_dim, "policy.lidar_encoder.feature_dim"), in_channels=in_channels)
