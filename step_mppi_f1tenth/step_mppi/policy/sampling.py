"""[PAPER] Reparameterised sampling and Gaussian entropy.

u_k = mu + L eps_k,  eps_k ~ N(0, I)                       (paper eq. re-trick)
H(z) = 1/2 log((2 pi e)^d det Sigma) = sum_i log L_ii + d/2 (1 + log 2 pi)
"""

from __future__ import annotations

import math

import torch

from step_mppi.types import DistParams


def sample_actions(dist: DistParams, num_samples: int, generator: torch.Generator | None = None
                   ) -> tuple[torch.Tensor, torch.Tensor]:
    """Draw K reparameterised candidates.

    Returns:
        samples: (B, K, 2), differentiable in mean and std.
        eps: (B, K, 2) standard normal draws.
    """
    B, d = dist.mean.shape
    eps = torch.randn(B, num_samples, d, device=dist.mean.device, dtype=dist.mean.dtype, generator=generator)
    return dist.mean.unsqueeze(1) + dist.std.unsqueeze(1) * eps, eps


def gaussian_entropy(dist: DistParams) -> torch.Tensor:
    """Entropy of the diagonal Gaussian, (B,)."""
    d = dist.std.shape[-1]
    return torch.log(dist.std).sum(-1) + 0.5 * d * (1.0 + math.log(2.0 * math.pi))
