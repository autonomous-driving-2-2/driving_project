"""[PAPER] Learned single-step cost weights phi and MPPI temperature lambda.

Both are standalone parameters (not state-dependent network outputs):
    weights = softmax(phi_raw)      — normalised, removes the scale ambiguity with lambda
    lambda  = softplus(lambda_raw)  — strictly positive
The initial values come from config (``cost_weight_init``, ``temperature_init``);
trained values live in checkpoints.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from step_mppi.config import req


class StepMPPIParams(nn.Module):
    def __init__(self, feature_names: list[str], weight_init, temperature_init: float):
        super().__init__()
        F = len(feature_names)
        if weight_init == "uniform":
            w0 = torch.full((F,), 1.0 / F)
        elif isinstance(weight_init, dict):
            w0 = torch.tensor([float(weight_init[n]) for n in feature_names])
            if (w0 <= 0).any():
                raise ValueError("initial cost weights must be positive (softmax parameterisation)")
            w0 = w0 / w0.sum()
        else:
            raise ValueError("cost_weight_init must be 'uniform' or {feature: weight}")
        if temperature_init <= 0:
            raise ValueError("temperature_init must be > 0")
        self.feature_names = list(feature_names)
        self.phi_raw = nn.Parameter(torch.log(w0))
        # inverse softplus
        self.lambda_raw = nn.Parameter(torch.tensor(temperature_init + math.log(-math.expm1(-temperature_init))))

    @property
    def weights(self) -> torch.Tensor:
        return torch.softmax(self.phi_raw, 0)

    @property
    def temperature(self) -> torch.Tensor:
        return nn.functional.softplus(self.lambda_raw)

    def as_dict(self) -> dict:
        with torch.no_grad():
            return {"weights": dict(zip(self.feature_names, self.weights.tolist())),
                    "temperature": float(self.temperature)}

    @classmethod
    def from_config(cls, cfg, feature_names: list[str]) -> "StepMPPIParams":
        sc = cfg.step_mppi
        return cls(feature_names, req(sc.cost_weight_init, "step_mppi.cost_weight_init"),
                   float(req(sc.temperature_init, "step_mppi.temperature_init")))
