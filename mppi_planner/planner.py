"""학습된 planner 불러오기 + 한 스텝 계획 (정책 → MPPI 가중평균 경로 → Pure Pursuit 명령)."""

from __future__ import annotations

import math
from pathlib import Path

import torch
import yaml

from environment import World, cost_ctx, model_inputs, stack_obs
from model import PolarPathPolicy
from mppi_sampling import FEATURES, PathCost, polar_to_xy, sample_and_average, prepare_noise
from pure_pursuit import PPParams, PurePursuit

ROOT = Path(__file__).resolve().parent


class Planner:
    """관측 하나 → 평균 경로 (θ, v). 학습된 모델·cost·λ를 묶음."""

    def __init__(self, model, cost, log_lam, K: int, seed: int = 0, mode: str = "mppi", sigma_min=None,
                 noise: str = "iid", selector=None):
        self.model, self.cost, self.log_lam, self.K, self.noise = model, cost, log_lam, K, noise
        # 새 샘플러 사전 준비는 양진우 담당. 제어 시작 전 계산하며 난수는 소비하지 않음.
        if isinstance(noise, dict):
            prepare_noise(noise, cost.radii, cost.radii.device, cost.radii.dtype)
        self.selector = selector   # gap_select.GapSelector: 그룹별 가중평균 후 가장 좋은 그룹 (None = 전체 가중평균)
        self.var_min = None if sigma_min is None else torch.tensor(sigma_min, dtype=torch.float32) ** 2
        self.mode = mode           # "mppi": K개 가중평균, "mean": 정책 평균만
        self.gen = torch.Generator().manual_seed(seed)
        self.last = None
        self.spatial_nominal = None  # 양진우: 선택적으로 사용하는 공간 재투영 상태

    # Planner.plan의 공간 재투영·투영·제어기 곡률 분기는 양진우 담당.
    @torch.no_grad()
    def plan(self, obs: dict):
        b = stack_obs([obs])
        mean, var = self.model(*model_inputs(self.model, b))
        if self.var_min is not None:
            var = torch.maximum(var, self.var_min)      # 샘플링 σ 하한 (MPPI 탐색 폭 유지)
        if self.mode == "mean":
            path, samples, w = mean, None, None
        else:
            ctx = cost_ctx(b)
            center,score = mean,self.cost
            if isinstance(self.noise,dict) and self.noise.get('cost_geometry')=='cpp':
                # C++ PP 곡률과 동일한 비용 평가 연결은 양진우 담당.
                from mppi_noise.controller_cost import ControllerMatchedCost
                score=ControllerMatchedCost(self.cost,float(obs.get('sampling_offset',.27)))
            # ProxPI-inspired 연결은 양진우 담당. 기본 실행 경로에는 적용하지 않음.
            use_nominal = isinstance(self.noise,dict) and self.noise.get('prior_mode')=='proximal'
            warp_hold = isinstance(self.noise,dict) and self.noise.get('reproject_group_hold',False)
            if warp_hold and self.selector is None:raise ValueError('reproject_group_hold requires --gap true')
            if use_nominal or warp_hold:
                from mppi_noise.proximal import SpatialNominal,ProximalCost
                if self.spatial_nominal is None:self.spatial_nominal=SpatialNominal(self.cost.radii,self.noise)
                carried=self.spatial_nominal.center(mean,obs,ctx)
                if warp_hold and self.spatial_nominal.last_source=='reprojected_previous':
                    self.selector.prev_theta=carried[0,:,0].detach().clone().cpu()
                if use_nominal:
                    center=carried
                    score=ProximalCost(score,mean,float(self.noise.get('prior_weight',.02)))
            path, samples, costs, w = sample_and_average(center, var, self.K, ctx, score,
                                                         self.log_lam.exp(), generator=self.gen, noise=self.noise)
            if self.selector is not None:
                path = self.selector(samples, costs, ctx, score, float(self.log_lam.exp()))
            if isinstance(self.noise,dict) and self.noise.get('projection'):
                # 최종 경로 재투영은 비용이 증가하지 않을 때만 반영 (안전 보장은 아님).
                from mppi_noise.projection import project_candidates
                polished=project_candidates(path[:,None],self.cost.radii,self.noise,self.cost.kappa_max)[:,0]
                if bool((score(polished[:,None],ctx)<=score(path[:,None],ctx)).all()):path=polished
            if use_nominal or warp_hold:self.spatial_nominal.commit(path,obs)
        self.last = {"mean": mean[0], "samples": None if samples is None else samples[0],
                     "weights": None if w is None else w[0]}
        th, v = path[0, :, 0], path[0, :, 1]
        return polar_to_xy(th, self.cost.radii).numpy(), v.numpy()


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


REMOVED_COST_PARAMS = ("obstacle_speed_weight", "obstacle_speed_margin", "obstacle_speed_per_v", "obstacle_depth",
                       "obs_lat_width", "obs_lat_window")
OLD_FEATURES = ("raceline_lat", "raceline_speed", "collision", "obstacle_lat", "curvature", "lat_accel", "long_accel",
                "smooth_theta", "smooth_v", "speed_reward")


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
                  rl_start=pc["rl_start"])
    radii = ring_radii(pc)
    model = PolarPathPolicy(n_rings=len(radii), k_raceline=pc["k_raceline"], theta_max=pc["theta_max"],
                            v_max=pc["v_max"])
    # 장애물 항(obstacle_lat/obstacle_speed/obstacle_depth)은 제거됨 → 예전 설정에 키가 남아 있어도 무시
    params = {k: v for k, v in cc.get("params", {}).items() if k not in REMOVED_COST_PARAMS}
    features = [f for f in (cc.get("features") or FEATURES) if f != "obstacle_lat"]
    weights = {k: v for k, v in (cc.get("weights") or {}).items() if k != "obstacle_lat"}
    cost = PathCost(radii, world.beam_angles, features=features, scales=cc.get("scales"),
                    weights=weights, **params)
    sd = torch.load(checkpoint, map_location="cpu")
    model.load_state_dict(sd["model"])
    cs = dict(sd["cost"])
    if cs["w"].numel() == len(OLD_FEATURES) and cost.w.numel() == len(OLD_FEATURES) - 1:
        keep = [i for i, f in enumerate(OLD_FEATURES) if f != "obstacle_lat"]   # 장애물 항 있던 체크포인트: obstacle_lat 빼기
        cs["w"], cs["scales"] = cs["w"][keep], cs["scales"][keep]
    cost.load_state_dict(cs)
    model.eval()
    log_lam = torch.as_tensor(sd.get("log_lam", math.log(cc.get("lam", 1.0)))).detach().clone()
    planner = Planner(model, cost, log_lam, pc["K_eval"], sigma_min=pc.get("sigma_min"), noise=pc.get("noise", "iid"))
    pp = PurePursuit(PPParams(**cfg["pp"]))
    return world, planner, pp, cfg
