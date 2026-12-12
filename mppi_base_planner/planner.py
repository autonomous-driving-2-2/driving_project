"""플래너: 관측 → 신경망 (경로 평균·분산) → MPPI 샘플 K 개 채점·가중평균 → 묶음 선택 → 경로 (xy, v).

gym 학습·평가 (train.py, evaluate.py) 와 ROS 노드 (ros_node.py) 가 같은 Planner 를 쓴다.
설정 파일 하나 (configs/*.yaml) 가 모델 모양·cost·샘플링을 모두 정하고, 체크포인트는 모델 가중치만 준다.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path

import numpy as np
import torch
import yaml

from gap_select import GapSelector
from model import PolarPathPolicy
from mppi_sampling import FEATURES, PathCost, polar_to_xy, sample_and_average
from world import World, cost_ctx, model_inputs, stack_obs

ROOT = Path(__file__).resolve().parent

# 예전 실험 설정에 남아 있을 수 있는 cost 옵션: 지금 코드는 아래 값으로 고정 (다른 값이면 오류)
FIXED_COST_PARAMS = {"dyn_power": 1.0, "kappa_mode": "robust", "accel_dist": "radial", "raceline_speed_mode": "below",
                     "raceline_lat_ramp": 0.0, "lat_accel_gamma": 1.0, "path_param": "theta", "temporal_weight": 0.0,
                     "speed_reward_mask": -1}


# fill_narrow_gaps 함수는 김민호 담당
def fill_narrow_gaps(scan: np.ndarray, angles: np.ndarray, width: float, jump: float) -> np.ndarray:
    """라이다 (N,) 에서 차보다 좁은 틈을 메운다.
    이웃 빔 거리가 jump 넘게 튀는 곳 = 물체 끝 (틈 시작). 그 끝점 p_i 에서 틈 건너편으로 빔을 따라가며
    처음으로 p_i 와 거리 (코사인 법칙) 가 width 보다 가까운 점 p_j 를 찾고, 있으면 그 사이 빔을
    두 끝점을 잇는 선분까지 거리로 바꾼다 (원래보다 가까워질 때만). width 이상 벌어진 틈은 그대로 둔다."""
    r = np.asarray(scan, dtype=np.float64)
    n = len(r)
    u = np.stack([np.cos(angles), np.sin(angles)], -1)
    p = r[:, None] * u
    out = r.copy()

    def fill(i, j):
        e = p[j] - p[i]
        k = np.arange(i + 1, j)
        den = u[k, 0] * e[1] - u[k, 1] * e[0]                 # 빔 k 와 선분 i–j 의 교점 거리 t = (p_i × e) / (u_k × e)
        t = (p[i, 0] * e[1] - p[i, 1] * e[0]) / np.where(np.abs(den) < 1e-9, np.nan, den)
        ok = np.isfinite(t) & (t > 0)
        out[k[ok]] = np.minimum(out[k[ok]], t[ok])

    dr = np.diff(r)
    for i in np.flatnonzero(dr > jump):                      # 왼쪽 끝 (i 가까움, i+1 멂) → 오른쪽으로 찾기
        js = np.arange(i + 2, n)
        hit = js[np.linalg.norm(p[js] - p[i], axis=1) < width]
        if hit.size:
            fill(i, hit[0])
    for j in np.flatnonzero(dr < -jump) + 1:                 # 오른쪽 끝 (j 가까움, j-1 멂) → 왼쪽으로 찾기
        is_ = np.arange(0, j - 1)
        hit = is_[np.linalg.norm(p[is_] - p[j], axis=1) < width]
        if hit.size:
            fill(hit[-1], j)
    return out.astype(np.asarray(scan).dtype)


# Planner 클래스는 김민호 담당
class Planner:
    # __init__ 함수는 김민호 담당
    def __init__(self, model, cost, log_lam, K: int, sigma_min=None, noise: str = "mixbs5_vshift",
                 selector: GapSelector | None = None, device: str = "cpu", seed: int = 0, gap_fill=None):
        self.device = torch.device(device)                 # 모델·cost 계산 장치 (관측 정규화·묶기는 CPU)
        self.model, self.cost = model.to(self.device), cost.to(self.device)
        self.log_lam, self.K, self.noise, self.selector = log_lam, K, noise, selector
        self.var_min = None if sigma_min is None else torch.tensor(sigma_min, dtype=torch.float32) ** 2
        self.gen = torch.Generator(device=self.device).manual_seed(seed)
        self.gap_fill = gap_fill if gap_fill and gap_fill.get("width", 0) > 0 else None   # {width, jump}: 좁은 틈 메우기
        self.last = None

    # reset 함수는 김민호 담당
    def reset(self):
        if self.selector is not None:
            self.selector.reset()

    # plan 함수는 김민호 담당
    @torch.no_grad()
    def plan(self, obs: dict):
        """관측 하나 → 라이다 기준 경로 점 (n, 2), 점마다 목표 속도 (n,)."""
        b = stack_obs([obs])
        dev = self.device
        scan_in, x_in = model_inputs(self.model, b)
        mean, var = self.model(scan_in.to(dev), x_in.to(dev))
        if self.var_min is not None:
            var = torch.maximum(var, self.var_min.to(dev))   # 샘플링 σ 하한 (MPPI 탐색 폭 유지)
        ctx = cost_ctx(b)
        if self.gap_fill is not None:                        # cost·묶음 나누기만 메운 라이다 (모델 입력은 원래 라이다)
            ang = self.cost.beam_angles.cpu().numpy()
            sc = ctx["scan"].cpu().numpy()
            ctx["scan"] = torch.as_tensor(np.stack([fill_narrow_gaps(s, ang, self.gap_fill["width"], self.gap_fill.get("jump", 0.3))
                                                    for s in sc]))
        ctx = {k: v.to(dev) for k, v in ctx.items()}
        lam = self.log_lam.exp()
        path, samples, costs, w = sample_and_average(mean, var, self.K, ctx, self.cost, lam,
                                                     generator=self.gen, noise=self.noise)
        if self.selector is not None:
            path = self.selector(samples, costs, ctx, self.cost, float(lam))
        self.last = {"mean": mean[0].cpu(), "samples": samples[0].cpu(), "weights": w[0].cpu()}
        path = path.cpu()
        return polar_to_xy(path[0, :, 0], self.cost.radii.cpu()).numpy(), path[0, :, 1].numpy()


# path_to_waypoints 함수는 최영진 담당 (#7 ros_node.local_waypoints 를 김민호가 옮김)
def path_to_waypoints(xy, speeds, pose, offset):
    """라이다 기준 경로 → 맵 기준 웨이포인트 (/local_waypoints 와 같은 값).
    차 위치 (base_link) 를 첫 점으로 넣고, 곡률은 연속 세 점의 외접원. 반환 (N, 8): x, y, vx, share, s, kappa, psi, ax
    (C++ PP 의 WpRow 순서, share·ax 는 0)."""
    xy, speeds = np.asarray(xy, dtype=float), np.asarray(speeds, dtype=float)
    if xy.ndim != 2 or xy.shape[1] != 2 or len(xy) < 2 or speeds.shape != (len(xy),):
        raise ValueError("expected two or more XY samples with one speed each")
    if not np.isfinite(xy).all() or not np.isfinite(speeds).all():
        raise ValueError("non-finite planned path")
    local = np.vstack(([0., 0.], xy + [offset, 0.]))
    speed = np.r_[speeds[0], speeds]
    keep = np.r_[True, np.linalg.norm(np.diff(local, axis=0), axis=1) > 1e-6]
    local, speed = local[keep], speed[keep]
    if len(local) < 3:
        raise ValueError("insufficient distinct samples for curvature")
    x, y, yaw = pose
    co, si = math.cos(yaw), math.sin(yaw)
    points = local @ np.array([[co, si], [-si, co]]) + [x, y]
    segments = np.diff(points, axis=0)
    length = np.linalg.norm(segments, axis=1)
    distance = np.r_[0., np.cumsum(length)]
    before, after = segments[:-1], segments[1:]
    chord = np.linalg.norm(before + after, axis=1)
    if np.any(chord < 1e-6) or np.any(length < 1e-6):
        raise ValueError("degenerate planned path")
    cross = before[:, 0] * after[:, 1] - before[:, 1] * after[:, 0]
    middle = 2 * cross / (length[:-1] * length[1:] * chord)
    curvature = np.r_[middle[0], middle, middle[-1]]
    headings = np.unwrap(np.arctan2(segments[:, 1], segments[:, 0]))
    heading = np.r_[headings[0], (headings[:-1] + headings[1:]) / 2, headings[-1]]
    psi = np.arctan2(np.sin(heading), np.cos(heading))
    n = len(points)
    return np.column_stack([points[:, 0], points[:, 1], np.maximum(0., speed), np.zeros(n), distance,
                            curvature, psi, np.zeros(n)])


# ---------------------------------------------------------------------------------- 설정·불러오기
# _merge 함수는 김민호 담당
def _merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in (b or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


# load_cfg 함수는 김민호 담당
def load_cfg(paths) -> dict:
    """yaml 여러 개를 차례로 덮어 합침 (상대 경로는 이 폴더 기준도 찾음)."""
    cfg: dict = {}
    for p in [paths] if isinstance(paths, (str, Path)) else paths:
        p = Path(p)
        if not p.is_absolute() and not p.exists():
            p = ROOT / p
        cfg = _merge(cfg, yaml.safe_load(open(p)))
    return cfg


# set_key 함수는 김민호 담당
def set_key(cfg: dict, kv: str) -> None:
    """'a.b.c=값' 덮어쓰기 (값은 yaml)."""
    k, v = kv.split("=", 1)
    *head, last = k.split(".")
    d = cfg
    for h in head:
        d = d.setdefault(h, {})
    d[last] = yaml.safe_load(v)


# ring_radii 함수는 김민호 담당
def ring_radii(pc: dict) -> torch.Tensor:
    """링 반지름 r_i = r0 · ratio^i (i = 0..n-1)."""
    return pc["r0"] * pc["ratio"] ** torch.arange(pc["n_rings"], dtype=torch.float32)


# make_world 함수는 김민호 담당
def make_world(cfg: dict, map_name: str | None = None) -> World:
    pc, tr = cfg["planner"], cfg.get("track", {})
    return World(map_name or tr.get("map_name") or cfg.get("maps", ["hyhall12"])[0], k_raceline=pc["k_raceline"],
                 rl_spacing=pc["rl_spacing"], rl_start=pc["rl_start"], race_stack=tr.get("race_stack"))


# build 함수는 김민호 담당
def build(cfg: dict, map_name: str | None = None):
    """설정 → (world, model, cost, log_lam). 모델은 새로 만든 가중치."""
    pc, cc = cfg["planner"], cfg["cost"]
    world = make_world(cfg, map_name)
    radii = ring_radii(pc)
    if pc.get("use_acc") or pc.get("use_vel"):
        raise ValueError("planner.use_acc / use_vel: 지금 모델은 속도·가속도 입력을 쓰지 않음")
    model = PolarPathPolicy(n_rings=len(radii), k_raceline=pc["k_raceline"], theta_max=pc["theta_max"],
                            v_max=pc["v_max"])
    params = dict(cc.get("params", {}))
    for k, v in FIXED_COST_PARAMS.items():
        if k in params and params.pop(k) != v:
            raise ValueError(f"cost.params.{k}: 지금 코드는 {v} 만 지원")
    cost = PathCost(radii, world.beam_angles, features=cc.get("features") or FEATURES, scales=cc.get("scales"),
                    weights=cc.get("weights"), **params)
    return world, model, cost, torch.tensor(math.log(cc["lam"]))


# make_planner 함수는 김민호 담당
def make_planner(cfg: dict, model, cost, log_lam, world: World, device: str = "cpu", seed: int = 0) -> Planner:
    pc = cfg["planner"]
    gap = pc.get("gap")
    sel = GapSelector(cost.radii, world.beam_angles, gap.get("jump", 0.3), gap.get("hold_bonus", 200.0)) if gap else None
    return Planner(model, cost, log_lam, pc["K_eval"], sigma_min=pc.get("sigma_min"), noise=pc["noise"],
                   selector=sel, device=device, seed=seed, gap_fill=pc.get("gap_fill"))


# load_planner 함수는 김민호 담당
def load_planner(config, checkpoint, map_name: str | None = None, overrides=(), device: str = "cpu"):
    """설정 (yaml 경로 또는 목록) + 체크포인트 → (world, planner, cfg). overrides: 'a.b=값' 목록."""
    cfg = load_cfg(config)
    for kv in overrides:
        set_key(cfg, kv)
    world, model, cost, log_lam = build(cfg, map_name)
    sd = torch.load(checkpoint, map_location="cpu")
    model.load_state_dict(sd["model"])
    model.eval()
    return world, make_planner(cfg, model, cost, log_lam, world, device), cfg
