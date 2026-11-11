"""Checkpoints hold *learned* values only (policy weights, phi_raw, lambda_raw, optimizer
state) plus a config snapshot for provenance. Initial hyperparameters stay in YAML."""

from __future__ import annotations

from pathlib import Path

import torch


def save_checkpoint(path: Path, system, optimizer, iteration: int) -> None:
    torch.save({
        "iteration": iteration,
        "policy": system.policy.state_dict(),
        "step_mppi_params": system.params.state_dict(),
        "learned_values": system.params.as_dict(),
        "feature_names": system.features.names,
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "config": system.cfg.to_dict(),
    }, path)


def load_checkpoint(path: Path, system, optimizer=None) -> int:
    ck = torch.load(path, map_location=system.cfg.device)
    if ck["feature_names"] != system.features.names:
        raise ValueError(f"checkpoint features {ck['feature_names']} != config {system.features.names}")
    system.policy.load_state_dict(ck["policy"])
    system.params.load_state_dict(ck["step_mppi_params"])
    if optimizer is not None and ck.get("optimizer"):
        optimizer.load_state_dict(ck["optimizer"])
    return int(ck["iteration"])
