"""학습된 planner 불러오기 + 한 스텝 계획 (정책 → MPPI 가중평균 경로 → Pure Pursuit 명령)."""

from __future__ import annotations

import math
from pathlib import Path

import torch
import yaml

from environment import World, cost_ctx, model_inputs, stack_obs
from model import PolarPathPolicy
from mppi_sampling import FEATURES, PathCost, polar_to_xy, sample_and_average
from pure_pursuit import PPParams, PurePursuit
from path_guard import PathGuard

ROOT = Path(__file__).resolve().parent


class Planner:
    """관측 하나 → 평균 경로 (θ, v). 학습된 모델·cost·λ를 묶음."""

    def __init__(self, model, cost, log_lam, K: int, seed: int = 0, mode: str = "mppi", sigma_min=None,
                 noise: str = "iid"):
        self.model, self.cost, self.log_lam, self.K, self.noise = model, cost, log_lam, K, noise
        self.var_min = None if sigma_min is None else torch.tensor(sigma_min, dtype=torch.float32) ** 2
        self.mode = mode           # "mppi": K개 가중평균, "mean": 정책 평균만
        self.gen = torch.Generator().manual_seed(seed)
        self.last = None

    @torch.no_grad()
    def plan(self, obs: dict):
        b = stack_obs([obs])
        mean, var = self.model(*model_inputs(self.model, b))
        if self.var_min is not None:
            var = torch.maximum(var, self.var_min)      # 샘플링 σ 하한 (MPPI 탐색 폭 유지)
        if self.mode == "mean":
            path, samples, w = mean, None, None
        else:
            path, samples, _, w = sample_and_average(mean, var, self.K, cost_ctx(b), self.cost,
                                                     self.log_lam.exp(), generator=self.gen, noise=self.noise)
        self.last = {"mean": mean[0], "samples": None if samples is None else samples[0],
                     "weights": None if w is None else w[0]}
        th, v = path[0, :, 0], path[0, :, 1]
        xy, speeds = polar_to_xy(th, self.cost.radii).numpy(), v.numpy()
        if getattr(self, "guard", None) is not None:
            xy, speeds = self.guard.select(xy, speeds, self.last["samples"], self.last["weights"], obs)
        return xy, speeds


def act(planner: Planner, pp: PurePursuit, obs: dict):
    xy, v = planner.plan(obs)
    steer, speed, info = pp(xy, v, float(obs["v0"]))
    info["path_xy"], info["path_v"] = xy, v
    return steer, speed, info


def ring_radii(pc: dict) -> torch.Tensor:
    """지수 간격 링 반지름 r_i = r0 · ratio^i (i = 0..n-1). radii가 직접 주어지면 그 값."""
    if pc.get("radii"):
        return torch.tensor(pc["radii"], dtype=torch.float32)
    return pc["r0"] * pc["ratio"] ** torch.arange(pc["n_rings"], dtype=torch.float32)


def load(config: str | Path = ROOT / "config.yaml", checkpoint: str | Path = ROOT / "checkpoint.pt",
         race_stack: str | None = None, pp_overrides=()):
    """config + checkpoint → (world, planner, pp, cfg)."""
    cfg = yaml.safe_load(open(config))
    if race_stack:
        cfg["track"]["race_stack"] = race_stack
    for kv in pp_overrides:
        k, v = kv.split("=")
        cfg["pp"][k] = yaml.safe_load(v)
    pc, cc = cfg["planner"], cfg["cost"]
    world = World(cfg["sim"], cfg["track"], k_raceline=pc["k_raceline"], rl_spacing=pc["rl_spacing"],
                  rl_start=pc["rl_start"], max_obstacle_points=pc["max_obstacle_points"])
    radii = ring_radii(pc)
    model = PolarPathPolicy(n_rings=len(radii), k_raceline=pc["k_raceline"], theta_max=pc["theta_max"],
                            v_max=pc["v_max"])
    cost = PathCost(radii, world.beam_angles, features=cc.get("features") or FEATURES, scales=cc.get("scales"),
                    weights=cc.get("weights"), **cc.get("params", {}))
    sd = torch.load(checkpoint, map_location="cpu")
    model.load_state_dict(sd["model"])
    cost.load_state_dict(sd["cost"])
    model.eval()
    log_lam = torch.as_tensor(sd.get("log_lam", math.log(cc.get("lam", 1.0)))).detach().clone()
    planner = Planner(model, cost, log_lam, pc["K_eval"], sigma_min=pc.get("sigma_min"), noise=pc.get("noise", "iid"))
    planner.guard = PathGuard(world, cfg.get("tracking_speed", {}))
    planner.guard.world_radii = radii
    pp = PurePursuit(PPParams(**cfg["pp"]))
    return world, planner, pp, cfg
