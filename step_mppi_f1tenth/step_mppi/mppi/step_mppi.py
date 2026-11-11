"""[PAPER] Single-step MPPI layer  u^mppi = MPPI(z_h, s^(1:K); phi, lambda).

    u_k   = mu + L eps_k                                   (reparameterisation)
    x_k'  = f(x, u_k)                                      (one control step, differentiable)
    s_k   = c_phi(x_k', u_k; r) = sum_i phi_i feature_i
    w_k   = softmax_k(-s_k / lambda)
    u     = sum_k w_k u_k

"Single-step" = one-step lookahead per candidate (K candidates, not a horizon rollout).
The paper derives closed-form Jacobians of this layer; PyTorch autograd through the
same expressions produces them (checked in tests/test_step_mppi_grad.py against the
paper's d u/d phi and d u/d lambda formulas). Subtracting min_k s_k before the softmax
leaves w unchanged and only improves numerical range.
"""

from __future__ import annotations

import torch

from step_mppi.dynamics.integrators import ControlStepModel
from step_mppi.mppi.cost_features import SingleStepFeatures
from step_mppi.mppi.learned_params import StepMPPIParams
from step_mppi.policy.sampling import sample_actions
from step_mppi.types import CostContext, DistParams, StepMPPIOutput


class StepMPPI:
    def __init__(self, model: ControlStepModel, features: SingleStepFeatures, params: StepMPPIParams,
                 action_low: list[float], action_high: list[float], clamp_samples: bool = False):
        self.model = model
        self.features = features
        self.params = params
        self.low = torch.tensor(action_low)
        self.high = torch.tensor(action_high)
        self.clamp_samples = clamp_samples

    def __call__(self, x: torch.Tensor, dist: DistParams, ctx: CostContext, num_samples: int,
                 generator: torch.Generator | None = None, prev_cmd: torch.Tensor | None = None) -> StepMPPIOutput:
        """Args: x (B, 7) current state, dist z_h, ctx cost context, K samples, prev_cmd (B, 2) last
        Gym command (needed by the gym_pid actuator model)."""
        samples, _ = sample_actions(dist, num_samples, generator)                    # (B, K, 2)
        if self.clamp_samples:   # not in the paper; off by default
            samples = torch.maximum(torch.minimum(samples, self.high.to(samples)), self.low.to(samples))
        B, K, _ = samples.shape
        x_rep = x.unsqueeze(1).expand(B, K, x.shape[-1])
        pc = None if prev_cmd is None else prev_cmd.unsqueeze(1).expand(B, K, 2)
        x_next = self.model(x_rep, samples, pc)                                      # (B, K, 7)
        feats = self.features(x_next, samples, x, ctx)                               # (B, K, F)
        costs = feats @ self.params.weights                                          # (B, K)
        logits = -(costs - costs.min(dim=1, keepdim=True).values) / self.params.temperature
        weights = torch.softmax(logits, dim=1)
        action = (weights.unsqueeze(-1) * samples).sum(1)                            # (B, 2)
        return StepMPPIOutput(action=action, samples=samples, costs=costs, weights=weights,
                              next_states=x_next)
