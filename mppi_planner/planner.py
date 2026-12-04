"""학습된 planner 불러오기 + 한 스텝 계획 (정책 → MPPI 가중평균 경로 → Pure Pursuit 명령)."""

from __future__ import annotations

import math
from pathlib import Path

import torch
import yaml

from environment import World, cost_ctx, model_inputs, stack_obs
from model import PolarPathPolicy
from mppi_sampling import FEATURES, PathCost, polar_to_xy, sample_and_average, segment_point_dist
from pure_pursuit import PPParams, PurePursuit

ROOT = Path(__file__).resolve().parent


class Planner:
    """관측 하나 → 평균 경로 (θ, v). 학습된 모델·cost·λ를 묶음."""

    def __init__(self, model, cost, log_lam, K: int, seed: int = 0, mode: str = "mppi", sigma_min=None,
                 noise: str = "iid", selector=None):
        self.model, self.cost, self.log_lam, self.K, self.noise = model, cost, log_lam, K, noise
        self.selector = selector   # gap_select.GapSelector: 그룹별 가중평균 후 가장 좋은 그룹 (None = 전체 가중평균)
        self.var_min = None if sigma_min is None else torch.tensor(sigma_min, dtype=torch.float32) ** 2
        self.mode = mode           # "mppi": K개 가중평균, "mean": 정책 평균만
        self.gen = torch.Generator().manual_seed(seed)
        self.last = None
        self.v_shift = 0.0         # 샘플을 뽑는 중심 속도만 +v_shift (경로 모양·분산·비용은 그대로, 0 = 끔)
        # v_shift_mode: const = 항상 v_shift, clear = 모델 평균 경로가 지금 라이다로 처음 막히는 거리 d 로
        #   v_shift × clip((d − clear_d0) / (clear_d1 − clear_d0), 0, 1)   (mppi_base_planner evaluate 의 shift_clear 와 같음)
        self.v_shift_mode, self.clear_d0, self.clear_d1, self.clear_r = "const", 2.0, 4.0, None
        # obs_only: 막힘 판정에 빔이 이어진 라이다 덩어리 중 양 끝 거리 < small_ext 인 것만 (벽 무시). 지금 스캔만 씀, 저장 없음
        self.obs_only, self.small_ext = False, 0.8
        # obs_vcap = (v_obs, a, margin): 레이스라인 앞쪽 점이 라이다 점 obs_r 안에 처음 닿는 거리 d 로
        #   출력 속도 ≤ √(v_obs² + 2a·max(0, d − margin))
        self.obs_vcap, self.obs_r = None, 0.35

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
            if self.v_shift:
                f = self.clear_factor(mean, ctx) if self.v_shift_mode == "clear" else 1.0
                mean = torch.stack([mean[..., 0], mean[..., 1] + self.v_shift * f], -1)
            path, samples, costs, w = sample_and_average(mean, var, self.K, ctx, self.cost,
                                                         self.log_lam.exp(), generator=self.gen, noise=self.noise)
            if self.selector is not None:
                path = self.selector(samples, costs, ctx, self.cost, float(self.log_lam.exp()))
        self.last = {"mean": mean[0], "samples": None if samples is None else samples[0],
                     "weights": None if w is None else w[0]}
        th, v = path[0, :, 0], path[0, :, 1]
        if self.obs_vcap is not None and self.mode != "mean":
            v_obs, a_obs, m_obs = self.obs_vcap
            d = float(self.raceline_block(ctx)[0])
            if d < 1e8:
                v = torch.clamp(v, max=math.sqrt(v_obs ** 2 + 2 * a_obs * max(0.0, d - m_obs)))
        return polar_to_xy(th, self.cost.radii).numpy(), v.numpy()

    def lidar_points(self, ctx):
        sc = ctx["scan"]; ba = self.cost.beam_angles
        lid = torch.stack([sc * torch.cos(ba), sc * torch.sin(ba)], -1)            # (B, N, 2)
        if not self.obs_only:
            return lid
        from gap_select import cluster_labels
        lab, ncl = cluster_labels(sc, 8.0, 0.3)
        keep = torch.zeros_like(sc, dtype=torch.bool)
        for b in range(sc.shape[0]):
            for c in range(int(ncl[b])):
                idx = (lab[b] == c).nonzero()[:, 0]
                if len(idx) and float((lid[b, idx[0]] - lid[b, idx[-1]]).norm()) < self.small_ext:
                    keep[b, idx] = True
        return torch.where(keep[..., None], lid, torch.full_like(lid, 1e3))

    def clear_factor(self, mean, ctx):
        pts = polar_to_xy(mean[..., 0], self.cost.radii)                            # (B, n, 2)
        verts = torch.cat([pts.new_zeros(pts.shape[0], 1, 2), pts], 1)
        clr = segment_point_dist(verts[:, None, :-1], verts[:, None, 1:], self.lidar_points(ctx))[:, 0]   # (B, n)
        blocked = clr < (self.cost.collision_margin if self.clear_r is None else self.clear_r)
        r = self.cost.radii
        d = torch.where(blocked.any(-1), r[blocked.float().argmax(-1)], r.new_full((pts.shape[0],), 1e9))
        return ((d - self.clear_d0) / (self.clear_d1 - self.clear_d0)).clamp(0.0, 1.0)[:, None]

    def raceline_block(self, ctx):
        rl = ctx["raceline"][..., :2]
        dmin = torch.cdist(rl, self.lidar_points(ctx)).min(-1).values               # (B, k)
        ahead = rl[..., 0] > 0.0
        seg = torch.cat([rl[:, :1].norm(dim=-1), (rl[:, 1:] - rl[:, :-1]).norm(dim=-1)], 1)
        s_along = torch.where(ahead, seg, torch.zeros_like(seg)).cumsum(1)
        blocked = ahead & (dmin < self.obs_r)
        return torch.where(blocked.any(1), s_along.gather(1, blocked.float().argmax(1, keepdim=True))[:, 0],
                           s_along.new_full((rl.shape[0],), 1e9))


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
    model = PolarPathPolicy(n_rings=len(radii), k_raceline=pc["k_raceline"], theta_max=pc["theta_max"], use_acc=pc.get("use_acc", True), use_vel=pc.get("use_vel", True),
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
