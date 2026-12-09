"""Gym 폐루프 주행: planner(모델 + MPPI 가중평균) → Pure Pursuit → Gym.

evaluate(): race_manager 장애물 배치(랩마다 새로), 충돌하면 장애물 뒤 레이스라인으로 옮겨 계속,
            step_mppi 평가와 같은 규칙(충돌/5초 정지/시간초과 없는 랩 = clean)으로 성공률·랩타임 계산.
collect():  학습 풀 갱신용(DAgger) on-policy 상태 수집.

    python3 evaluate.py --run runs/<name> [--ckpt ckpt_001000.pt] --seeds 2026 7 --laps 10
"""

from __future__ import annotations

import argparse
import json
import time

import yaml
from pathlib import Path

import numpy as np
import torch

from environment import PlannerEnv, World, cost_ctx, model_inputs, stack_obs
from gap_select import GapSelector
from mppi_sampling import prev_path_theta, polar_to_xy, project_on_raceline, sample_and_average, sample_noise, segment_point_dist
from pure_pursuit import PurePursuit

from step_mppi.evaluation.metrics import LapRecord, summarize  # noqa: E402
from step_mppi.evaluation.runner import _recovery_index  # noqa: E402


class _NoObstacles:
    """장애물 0개 평가용 (race_manager 배치기 대신)."""

    class _Layout:
        boxes: list = []

    def sample(self):
        return self._Layout()


class Planner:
    """관측 하나 → 평균 경로 (θ, v). 학습된 모델·cost·λ를 묶음."""

    def __init__(self, model, cost, log_lam, K: int, seed: int = 0, mode: str = "mppi", sigma_min=None,
                 noise: str = "iid", selector=None, device: str = "cpu"):
        self.model, self.cost, self.log_lam, self.K, self.noise = model, cost, log_lam, K, noise
        self.device = torch.device(device)   # model/cost 계산 장치 (관측 정규화·그룹 분류는 CPU)
        if self.device.type != "cpu":
            self.model, self.cost = model.to(self.device), cost.to(self.device)
        self.selector = selector   # gap_select.GapSelector: 그룹별 가중평균 후 가장 좋은 그룹 (None = 전체 가중평균)
        self.var_min = None if sigma_min is None else torch.tensor(sigma_min, dtype=torch.float32) ** 2
        self.mode = mode           # "mppi": K개 가중평균, "mean": 정책 평균만
        self.gen = torch.Generator(device=self.device).manual_seed(seed)   # GPU면 GPU 난수 (CPU와 난수열은 다름)
        self.last = None
        self.prev_world = None   # 직전 스텝 최종 경로 (월드 좌표), cost.temporal_weight > 0 일 때 씀
        # 샘플 중심 속도 (주행 때만, 학습 무관): none = 모델 평균 그대로, shift = +v_shift,
        # raceline = 링 점의 레이스라인 속도 × v_scale, max = max(모델 평균, 레이스라인 × v_scale) + v_shift
        self.v_center, self.v_shift, self.v_scale = "none", 0.0, 1.0
        self.clear_d0, self.clear_d1 = 2.0, 4.0     # shift_clear / shift_rl: 막힌 거리 d0 이하면 0, d1 이상이면 전부
        self.obs_only, self.small_ext = False, 0.8   # True: 막힘 판정에 작은 덩어리(장애물)만, 벽 무시
        self.clear_r = None                          # shift_clear: 경로 막힘 판정 거리 [m] (None = cost.collision_margin)
        self.obs_r = 0.35                            # shift_rl / obs_vcap: 레이스라인 점이 막혔다고 보는 라이다 거리 [m]
        self.n_cap_steps = self.n_plan_steps = 0    # 진단: obs_vcap 이 속도를 깎은 스텝 수 / 전체
        self.obs_vcap = None                         # (v_obs, a, margin): 출력 속도 ≤ √(v_obs² + 2a·max(0, d − margin)), d = 레이스라인 막힘 거리
        # 내보내는 경로 속도 (주행 때만): none = MPPI 속도, const = 모든 점 v_out_value (속도는 PP 곡률 미리보기가 정함)
        self.v_out, self.v_out_value = "none", 10.0
        # 가속도(ax, ay) 입력 시험: none = 그대로, zero = 0 으로, noise = 표준편차 acc_noise [m/s²] 가우시안 추가
        self.acc_mode, self.acc_noise, self.acc_rng = "none", 0.0, np.random.default_rng(0)
        # B-spline (bspline.py, 2026-11-30): mode none / pre = 샘플마다 비용 전에 맞춤 / post = 확정 경로만 /
        # post_best = 확정 경로 원본·스무딩 중 PathCost 낮은 쪽. dense = PP 에 촘촘한 점 (S_dense) 을 보냄
        self.smoother, self.spline_mode, self.spline_dense = None, "none", False
        # Biased-MPPI 보조 후보 (bspline.ancillary_paths): None = 끔, dict(offsets, ramp, vscales)
        self.anc = None
        # 다중 모드 재샘플 (Multimodal MPPI 식, 2026-12-01): (M, K2) = 1단계 그룹 중 cost 낮은 M 개 평균 주위에서 K2 개 더 → 다시 그룹 선택
        self.refine = None
        self.n_post_pick = self.n_post = 0          # 진단: post_best 에서 스무딩 쪽을 고른 횟수 / 전체

    def reset(self):
        self.prev_world = None

    def ancillary(self, ctx):
        if not self.anc:
            return None
        from bspline import ancillary_paths
        return ancillary_paths(ctx["raceline"], self.cost.radii, self.anc["offsets"], self.anc.get("ramp", 2.0),
                               self.anc.get("vscales", (1.0,)))

    def lidar_points(self, ctx):
        """지금 라이다 점 (B, N, 2). obs_only 면 빔이 이어진 덩어리 중 양 끝 거리 < small_ext 인 것(장애물 같은 것)만,
        나머지(벽)는 1e3 m 로 보냄. 지금 스캔만 씀 (저장 없음)."""
        sc = ctx["scan"]; ba = self.cost.beam_angles
        lid = torch.stack([sc * torch.cos(ba), sc * torch.sin(ba)], -1)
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

    def raceline_block(self, ctx):
        """ctx 레이스라인 점 (B, k, 3) 중 차 앞쪽에서 라이다 점이 obs_r 안에 있는 첫 점까지 레이스라인 거리 (B,). 없으면 1e9."""
        rl = ctx["raceline"][..., :2]
        lid = self.lidar_points(ctx)                                                       # (B, N, 2)
        dmin = torch.cdist(rl, lid).min(-1).values                                         # (B, k)
        ahead = rl[..., 0] > 0.0
        seg = torch.cat([rl[:, :1].norm(dim=-1), (rl[:, 1:] - rl[:, :-1]).norm(dim=-1)], 1)
        s_along = torch.where(ahead, seg, torch.zeros_like(seg)).cumsum(1)
        blocked = ahead & (dmin < self.obs_r)
        return torch.where(blocked.any(1), s_along.gather(1, blocked.float().argmax(1, keepdim=True))[:, 0],
                           s_along.new_full((rl.shape[0],), 1e9))

    def shift_speed_center(self, mean, ctx):
        """샘플을 뽑는 중심 속도만 바꿈 (경로 모양·분산·비용은 그대로). mean (B, n, 2)."""
        v = mean[..., 1]
        if self.v_center == "shift":
            v = v + self.v_shift
        elif self.v_center == "shift_clear":
            # 앞이 비었을 때만 올림 (지금 라이다만 봄, 저장 없음): 모델 평균 경로가 처음 막히는 링 거리 d (없으면 끝까지)
            # → v_shift × clip((d − clear_d0) / (clear_d1 − clear_d0), 0, 1)
            th = self.cost.to_theta(mean)[..., 0] if hasattr(self.cost, "to_theta") else mean[..., 0]
            pts = polar_to_xy(th, self.cost.radii)                                   # (B, n, 2)
            verts = torch.cat([pts.new_zeros(pts.shape[0], 1, 2), pts], 1)
            lid = self.lidar_points(ctx)
            clr = segment_point_dist(verts[:, None, :-1], verts[:, None, 1:], lid)[:, 0]   # (B, n)
            blocked = clr < (self.cost.collision_margin if self.clear_r is None else self.clear_r)
            r = self.cost.radii
            d = torch.where(blocked.any(-1), r[blocked.float().argmax(-1)], r.new_full((pts.shape[0],), 1e9))
            f = ((d - self.clear_d0) / (self.clear_d1 - self.clear_d0)).clamp(0.0, 1.0)
            v = v + self.v_shift * f[:, None]
        elif self.v_center == "shift_rl":
            # 레이스라인 앞쪽(입력 점, 최대 ~7 m)이 처음 막히는 거리로 올림 양 결정 (지금 라이다만, 저장 없음)
            d = self.raceline_block(ctx)
            f = ((d - self.clear_d0) / (self.clear_d1 - self.clear_d0)).clamp(0.0, 1.0)
            v = v + self.v_shift * f[:, None]
        else:
            th = self.cost.to_theta(mean)[..., 0] if hasattr(self.cost, "to_theta") else mean[..., 0]
            _, _, _, v_ref = project_on_raceline(polar_to_xy(th, self.cost.radii), ctx["raceline"])
            v_rl = self.v_scale * v_ref
            v = v_rl if self.v_center == "raceline" else torch.maximum(v, v_rl) + self.v_shift
        return torch.stack([mean[..., 0], v], -1)

    @torch.no_grad()
    def plan(self, obs: dict):
        if self.acc_mode != "none":
            obs = dict(obs)
            obs["acc"] = (np.zeros(2, np.float32) if self.acc_mode == "zero" else
                          (obs["acc"] + self.acc_rng.normal(0.0, self.acc_noise, 2)).astype(np.float32))
        b = stack_obs([obs])
        dev = self.device
        scan_in, x_in = model_inputs(self.model, b)
        mean, var = self.model(scan_in.to(dev), x_in.to(dev))
        self.sig_sum = getattr(self, "sig_sum", 0.0) + var[0].sqrt().mean(0).cpu()      # 진단: 모델 σ (θ, v) 링 평균 누적
        self.sig_n = getattr(self, "sig_n", 0) + 1
        if self.var_min is not None:
            var = torch.maximum(var, self.var_min.to(dev))      # 샘플링 σ 하한 (MPPI 탐색 폭 유지)
        if self.mode == "mean":
            path, samples, w = mean, None, None
        else:
            ctx = {k: v.to(dev) for k, v in cost_ctx(b).items()}
            if self.v_center != "none":
                mean = self.shift_speed_center(mean, ctx)
            if getattr(self.cost, "temporal_weight", 0) > 0 and self.prev_world is not None:
                th_p, m_p = prev_path_theta(self.prev_world, obs["laser_pose"], self.cost.radii.cpu())
                ctx["prev_theta"], ctx["prev_mask"] = th_p[None].to(dev), m_p[None].to(dev)
            path, samples, costs, w = sample_and_average(mean, var, self.K, ctx, self.cost,
                                                         self.log_lam.exp(), generator=self.gen, noise=self.noise,
                                                         smoother=self.smoother if self.spline_mode == "pre" else None,
                                                         extra=self.ancillary(ctx))
            if self.selector is not None:
                self.selector.cur_pose = obs["laser_pose"]
                keep = (self.selector.prev_theta, getattr(self.selector, "prev_world", None))
                path = self.selector(samples, costs, ctx, self.cost, float(self.log_lam.exp()))
                if self.refine and self.selector.last.get("n_groups", 1) >= 1:
                    M, K2 = self.refine
                    gc, gmn = self.selector.last["group_cost"], self.selector.last["group_means"]
                    top = torch.argsort(gc)[:M]
                    cen = gmn[top].to(dev)                                             # (m, n, 2)
                    m = cen.shape[0]
                    eps = sample_noise((m, K2 // m, *cen.shape[1:]), self.gen, self.noise, dev, cen.dtype)
                    s2 = (cen[:, None] + var.sqrt() * eps).reshape(1, -1, *cen.shape[1:])
                    s2 = torch.cat([s2, cen[None]], 1)                                 # 그룹 평균 자체도 후보
                    c2 = self.cost(s2, ctx)
                    samples, costs = torch.cat([samples, s2], 1), torch.cat([costs, c2], 1)
                    self.selector.prev_theta, self.selector.prev_world = keep          # 이번 스텝 첫 선택은 없던 일로
                    path = self.selector(samples, costs, ctx, self.cost, float(self.log_lam.exp()))
            if self.spline_mode in ("post", "post_best"):
                ps = self.smoother(path)
                if self.spline_mode == "post_best":
                    c2 = self.cost(torch.stack([path, ps], 1), ctx)[0]                 # (2,) 원본, 스무딩
                    self.n_post += 1
                    if float(c2[1]) <= float(c2[0]):
                        path = ps
                        self.n_post_pick += 1
                else:
                    path = ps
        th_of = self.cost.to_theta if hasattr(self.cost, "to_theta") else (lambda x: x)   # 곡률 출력이면 링 각도로
        self.last = {"mean": th_of(mean)[0].cpu(), "samples": None if samples is None else th_of(samples)[0].cpu(),
                     "weights": None if w is None else w[0].cpu()}
        path = th_of(path).cpu()
        th, v = path[0, :, 0], path[0, :, 1]
        if self.obs_vcap is not None and self.mode != "mean":
            v_obs, a_obs, m_obs = self.obs_vcap
            d = float(self.raceline_block(ctx)[0])
            if d < 1e8:
                cap = float(np.sqrt(v_obs ** 2 + 2 * a_obs * max(0.0, d - m_obs)))
                self.n_cap_steps += int(bool((v > cap).any()))
                v = torch.minimum(v, torch.tensor(cap))
            self.n_plan_steps += 1
        if self.v_out == "const":
            v = torch.full_like(v, self.v_out_value)
        xy = polar_to_xy(th, self.cost.radii.cpu())
        lx, ly, lyaw = (float(q) for q in obs["laser_pose"])
        c, s = np.cos(lyaw), np.sin(lyaw)
        self.prev_world = torch.stack([lx + c * xy[:, 0] - s * xy[:, 1], ly + s * xy[:, 0] + c * xy[:, 1]], -1)
        if self.spline_dense and self.smoother is not None:
            dn = self.smoother.apply(torch.stack([th, v], -1), "dense")
            return polar_to_xy(dn[:, 0], self.smoother.radii_dense).numpy(), dn[:, 1].numpy()
        return xy.numpy(), v.numpy()


def configure_spline(planner, spec: dict | None) -> None:
    """config planner.spline 또는 CLI → planner.smoother / spline_mode / spline_dense."""
    from bspline import make_smoother
    spec = spec or {}
    planner.smoother = make_smoother(spec, planner.cost.radii.cpu())
    planner.spline_mode = spec.get("mode", "none") if planner.smoother is not None else "none"
    planner.spline_dense = bool(spec.get("dense", False)) and planner.smoother is not None


HIST_TARGET = False   # True: 명령 이력에 PP 모양 바꾸기 전 목표 속도 (--hist-target)


def _reset_pp(pp, planner=None) -> None:
    """차를 순간이동시킨 뒤 PP 내부 상태(직전 조향, 가속도 기록, 웨이포인트)와 그룹 선택 기억 초기화."""
    if hasattr(pp, "reset"):
        pp.reset()
    if planner is not None and getattr(planner, "selector", None) is not None:
        planner.selector.reset()
    if planner is not None and hasattr(planner, "reset"):
        planner.reset()


def act(planner: Planner, pp: PurePursuit, obs: dict):
    xy, v = planner.plan(obs)
    if getattr(pp, "needs_obs", False):          # C++ PP 포팅판: 자세·가속도·레이스라인 횡오차가 필요
        steer, speed, info = pp(xy, v, obs)
    else:
        steer, speed, info = pp(xy, v, float(obs["v0"]))
    info["path_xy"], info["path_v"] = xy, v
    return steer, speed, info


def predict_obs(obs: dict, dt: float, beam_angles, max_range: float = 30.0) -> dict:
    """지연 보상 (2026-12-01): dt 초 뒤 차 자세를 지금 속도·요레이트로 예측 (등속 원호)하고,
    라이다 점·레이스라인을 그 자세 기준으로 옮김 (빔 재배치는 빔마다 최솟값). 계획 경로는 예측 자세 기준."""
    if dt <= 0:
        return obs
    st = np.asarray(obs["state"], dtype=np.float64)
    v, r = float(st[3]), float(st[5])
    dpsi = r * dt
    dx, dy = v * dt * np.cos(dpsi / 2), v * dt * np.sin(dpsi / 2)            # 차 기준 이동
    c, s_ = np.cos(-dpsi), np.sin(-dpsi)
    ba = np.asarray(beam_angles, dtype=np.float64)
    sc = np.asarray(obs["scan"], dtype=np.float64)
    px, py = sc * np.cos(ba) - dx, sc * np.sin(ba) - dy
    qx, qy = c * px - s_ * py, s_ * px + c * py
    ang, rng = np.arctan2(qy, qx), np.hypot(qx, qy)
    idx = np.clip(np.searchsorted((ba[:-1] + ba[1:]) / 2, ang), 0, len(ba) - 1)
    inside = (ang >= ba[0] - 0.02) & (ang <= ba[-1] + 0.02)
    new = np.full_like(sc, max_range)
    np.minimum.at(new, idx[inside], rng[inside])
    new = np.where(new >= max_range - 1e-6, sc, new)                          # 점이 안 들어온 빔은 원래 값
    rl = np.asarray(obs["rl"], dtype=np.float64).copy()
    rx, ry = rl[:, 0] - dx, rl[:, 1] - dy
    rl[:, 0], rl[:, 1] = c * rx - s_ * ry, s_ * rx + c * ry
    out = dict(obs)
    out["scan"], out["rl"] = new.astype(np.float32), rl.astype(np.float32)
    yaw = float(st[4]); cy, sy = np.cos(yaw), np.sin(yaw)
    st2 = st.copy(); st2[0] += cy * dx - sy * dy; st2[1] += sy * dx + cy * dy; st2[4] = yaw + dpsi
    out["state"] = st2
    lp = np.asarray(obs["laser_pose"], dtype=np.float64)
    out["laser_pose"] = np.array([lp[0] + cy * dx - sy * dy, lp[1] + sy * dx + cy * dy, lp[2] + dpsi], dtype=np.float32)
    return out


START_POSE = None  # --start-pose x y yaw
MU_SCALE = 1.0     # --mu-scale
MU_RAND = None     # --mu-rand lo hi: 시드마다 마찰 배율 무작위 (domain randomization)
START_BACK = 1.5  # 출발 (= 랩 경계, 장애물 재배치 지점) 이 출발선 몇 m 뒤. race_manager 제외 구역은 뒤 1 m 라 1.5 면 차 바로 앞에 생길 수 있음 → --start-back 0.5
CTRL = None     # --ctrl teacher: 학습용 제어 MPPI (ctrl_teacher.CtrlTeacher) 가 C++ PP 대신 (--latency 모드 전용)
STUDENT = None  # 2단계: {"net": student_ctrl.StudentCtrl|None, "beta": teacher 실행 확률, "record": list|None} (--ctrl teacher 필요)
TIMING = None   # ROS 타이밍 흉내 (--latency): {"mean": ms, "std": ms, "pp_period": ms} (None = 예전 동기식)


STOP_PERTURB = 0.0
PATH_PERTURB = 0.0
PATH_FLIP = 0.0

class _TimedStep:
    """ROS 처럼: 플래너 20 Hz (obs 시점 자세로 경로를 월드 좌표로 바꿔 둠) → 가우시안 지연 후 경로 교체,
    C++ PP 는 pp_period (기본 25 ms = 40 Hz) 마다 지금 자세로 최신 경로를 추종, 물리 10 ms 마다 마지막 명령 적용."""

    def __init__(self, env, pp, T, seed):
        self.env, self.pp, self.T = env, pp, T
        self.rng = np.random.default_rng(seed + 12345)
        self.ctrl = CTRL                     # 학습용 컨트롤러 teacher (ctrl_teacher.CtrlTeacher), None = C++ PP
        self.stu = STUDENT
        if self.stu is not None:
            from student_ctrl import ImuSim
            self.imu = ImuSim(np.random.default_rng(seed + 777))
        self.reset()

    def reset(self):
        self.active, self.cmd, self.t, self.next_pp, self.prev_v = None, (0.0, 0.0), 0.0, 0.0, None
        self.__dict__.pop("_last_tick", None)
        self.__dict__.pop("_pend", None); self.__dict__.pop("_applied", None)
        self._brake = 0
        self._bad_t = 0
        if getattr(self, "ctrl", None) is not None:
            self.ctrl.reset()
        if getattr(self, "stu", None) is not None:
            self.imu.reset()
            self.hist = [(0.0, 0.0)] * 3
            P = self.stu.get("ppo")
            if P is not None and P["rec"]:
                P["rec"][-1][6] = 1                                  # 에피소드 끝 (충돌·멈춤 후 재시작)

    def _teacher_cmd(self):
        """특권 정보로 제어 MPPI: 참 상태, 조향 지연 버퍼, 지금 라이다 월드 점, 경로 (+ 끝 뒤 레이스라인 6 m)."""
        g = self.env.gym
        car = g.env.sim.agents[0]
        st = np.array(car.state, dtype=np.float64)
        b = list(car.steer_buffer)[:2] + [0.0] * (2 - min(len(car.steer_buffer), 2))
        sc = np.asarray(g.scan(), dtype=np.float64)
        n = len(sc)
        ang = np.linspace(-4.7 / 2, 4.7 / 2, n) + st[4]
        lx, ly = st[0] + 0.27 * np.cos(st[4]), st[1] + 0.27 * np.sin(st[4])
        keep = (np.arange(n) % 4 == 0) & (sc < 8.0)
        pts = np.stack([lx + sc[keep] * np.cos(ang[keep]), ly + sc[keep] * np.sin(ang[keep])], -1)
        wp = self.active
        rl = self.env.w.raceline
        end = torch.tensor(wp[-1, :2], dtype=torch.float32)
        j = int(rl.nearest_index(end))
        step = max(1, int(round(0.3 / rl.ds)))
        idx = [(j + step * (i + 1)) % rl.n for i in range(int(6.0 / 0.3))]
        ext = np.zeros((len(idx), wp.shape[1]))
        ext[:, 0], ext[:, 1], ext[:, 2] = rl.x[idx].numpy(), rl.y[idx].numpy(), rl.v[idx].numpy()
        tgt = np.concatenate([wp, ext], 0)
        return self.ctrl.act(st, b, tgt, pts, init_cmd=self.cmd)

    def _bad_path(self, wp):
        """PATH_PERTURB > 0: 임의 구간 (1~2.5 s) 동안 장애물 근처 경로 점을 장애물 중심 쪽으로 당겨
        경로가 장애물을 스치거나 관통하게 만든다 (#13 플래너가 좁은 시케인에서 내는 경로 흉내)."""
        if PATH_PERTURB <= 0 or wp is None:
            return wp
        if getattr(self, "_bad_t", 0) <= 0:
            if self.rng.random() >= PATH_PERTURB:
                return wp
            self._bad_t, self._bad_k = int(self.rng.integers(40, 100)), float(self.rng.uniform(0.6, 1.1))
            self._bad_mode = "flip" if self.rng.random() < PATH_FLIP else "pull"
            self._flip_n, self._flip_off = 0, 0.0
        self._bad_t -= 1
        if self._bad_mode == "flip":                                # 플래너가 좌우를 번갈아 고르는 흔들림 흉내
            if self._flip_n <= 0:
                self._flip_n = int(self.rng.integers(3, 9))
                self._flip_off = float(self.rng.choice([-1.0, 1.0]) * self.rng.uniform(0.3, 0.9))
            self._flip_n -= 1
            out = np.array(wp, dtype=np.float64, copy=True)
            dxy = np.gradient(out[:, :2], axis=0)
            nrm = np.stack([-dxy[:, 1], dxy[:, 0]], -1) / np.maximum(np.linalg.norm(dxy, axis=1, keepdims=True), 1e-6)
            arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(out[:, :2], axis=0), axis=1))]
            out[:, :2] += nrm * (self._flip_off * np.clip(arc / 2.0, 0.0, 1.0))[:, None]
            return out
        boxes = getattr(self.env.gym, "_RaceCar", None)
        boxes = boxes.static_obstacles if boxes is not None else []
        if not boxes:
            return wp
        c = np.array([[b[0], b[1]] for b in boxes])
        out = np.array(wp, dtype=np.float64, copy=True)
        d = np.linalg.norm(out[:, None, :2] - c[None], axis=-1)            # (M, O)
        j = d.argmin(1); dm = d[np.arange(len(out)), j]
        w = np.clip((1.2 - dm) / 0.6, 0.0, 1.0) * self._bad_k                 # 가까운 점일수록 많이 당김
        shift = w * np.maximum(dm - 0.2, 0.0)
        u = (c[j] - out[:, :2]) / np.maximum(dm, 1e-6)[:, None]
        out[:, :2] += u * shift[:, None]
        return out

    def _student_tick(self):
        """student 입력 만들고 teacher 라벨 (DAgger): beta 확률로 teacher, 아니면 student 명령 실행."""
        from student_ctrl import make_obs, path_ego
        g = self.env.gym
        st = np.array(g.env.sim.agents[0].state, dtype=np.float64)
        imu = self.imu(st, max(getattr(self, "_dt_tick", self.T["pp_period"] / 1e3), 1e-3))
        n_path = getattr(self.stu.get("net"), "n_path", None)                  # 학습된 student 는 자기 점 수, 아니면 N_PATH
        pin = self._bad_path(self.active)                             # 학습용 외란: 장애물을 지나가는 경로 (플래너 실패 흉내)
        sc, vec = make_obs(g.scan(), imu, self.hist, path_ego(pin, (st[0], st[1], st[4]), n_path))
        S = self.stu
        if STOP_PERTURB > 0 and S.get("net") is not None:             # 외란: 임의 시점에 강제 감속·정지 → 정지 상태에서 재출발 학습/평가
            if getattr(self, "_brake", 0) > 0:
                self._brake -= 1
                from student_ctrl import OUT_SCALE
                cmd = (float(S["net"].raw(sc, vec)[0] * OUT_SCALE[0]), 0.0)
                self.hist = self.hist[1:] + [cmd]
                return cmd
            if self.rng.random() < STOP_PERTURB:
                self._brake = int(self.rng.integers(10, 60))
                P = S.get("ppo")
                if P is not None and P["rec"]:
                    P["rec"][-1][6] = max(P["rec"][-1][6], 2)       # 잘림: 외란 구간 (정책 행동 아님) 은 기록 안 함
                return self._student_tick()
        if S.get("ppo") is not None:                                 # 3단계 PPO 수집: 가우시안 탐색, 보상용 진행 s 기록
            P = S["ppo"]
            mu = S["net"].raw(sc, vec)                               # 정규화된 (조향, 속도)
            a = mu + P["sigma"] * self.rng.standard_normal(2)
            logp = float(-0.5 * (((a - mu) / P["sigma"]) ** 2).sum() - np.log(P["sigma"]).sum() - np.log(2 * np.pi))
            from student_ctrl import OUT_SCALE
            cmd = (float(a[0] * OUT_SCALE[0]), float(max(a[1] * OUT_SCALE[1], 0.0)))
            rl = self.env.w.raceline
            s_rl, d_rl = rl.frenet(torch.tensor([[st[0], st[1]]], dtype=torch.float32))
            priv = np.array([st[3], st[2], st[5], st[6], float(d_rl[0])], np.float32)
            rec = [sc, vec, priv, a.astype(np.float32), logp, float(s_rl[0]), 0]
            if P.get("grid") is not None:                            # grid-map reward terms (grid_reward.py)
                from grid_reward import path_terms
                G = P["grid"]
                G.set_boxes(g._RaceCar.static_obstacles if hasattr(g, "_RaceCar") else [])
                e, ok = path_terms(G, pin, (st[0], st[1]))
                rec += [e, G.body_margin(st[0], st[1], st[4]), ok]
            P["rec"].append(rec)
            self.hist = self.hist[1:] + [tuple(cmd)]
            return cmd
        if S.get("record") is None and S.get("net") is not None and S.get("beta", 0.0) <= 0.0:
            cmd = S["net"](sc, vec)                                  # student 단독 주행 (teacher 안 부름)
            self.hist = self.hist[1:] + [tuple(cmd)]
            return cmd
        lab = self._teacher_cmd()
        if S.get("record") is not None:
            S["record"].append((sc, vec, np.array(lab, np.float32)))
        if S.get("net") is None or self.rng.random() < S.get("beta", 0.0):
            cmd = lab
        else:
            cmd = S["net"](sc, vec)
        self.hist = self.hist[1:] + [tuple(cmd)]
        return cmd

    def _pp_obs(self):
        x = self.env.state()
        v = float(x[3]) * np.cos(float(x[6]))
        dt = self.T["pp_period"] / 1e3
        a = 0.0 if self.prev_v is None else (v - self.prev_v) / dt
        self.prev_v = v
        return {"state": x, "vel": np.array([v, 0.0]), "acc": np.array([a, 0.0])}

    def step(self, xy, v, obs):
        from cpp_pure_pursuit import local_waypoints as lw_cpp
        st = obs["state"]
        try:
            new_wp = lw_cpp(xy, v, (float(st[0]), float(st[1]), float(st[4])), self.pp.p.lidar_offset)
        except ValueError:
            new_wp = None
        d = float(np.clip(self.rng.normal(self.T["mean"], self.T["std"]), 0.0, 45.0))
        if self.active is None:
            self.active, d = new_wp, 0.0
        g = self.env.gym
        o, n = g.last_obs, 0
        for k in range(g.substeps):
            tk = self.t + 10.0 * k
            if new_wp is not None and 10.0 * k >= d:
                self.active, new_wp = new_wp, None
            if tk >= self.next_pp:
                self._dt_tick = (tk - getattr(self, "_last_tick", tk - self.T["pp_period"])) / 1e3
                self._last_tick = tk
                if self.ctrl is not None and self.active is not None and self.stu is not None:
                    self.cmd = self._student_tick()
                elif self.ctrl is not None and self.active is not None:
                    self.cmd = self._teacher_cmd()
                else:
                    steer, speed, _ = self.pp(None, None, self._pp_obs(), wp_world=self.active)
                    self.cmd = (steer, speed)
                ad = self.T.get("act_delay", 0.0)               # ROS 처럼 명령이 늦게 적용 (/drive → 다음 브리지 스텝 + 스캔 나이)
                if ad > 0:
                    self._pend = getattr(self, "_pend", []) + [(tk + ad + 10.0 * self.rng.random(), self.cmd)]
                    self.cmd = self._applied if hasattr(self, "_applied") else (0.0, 0.0)
                jit = self.T.get("jitter", 0.0)                 # ROS 시뮬처럼 제어 틱 간격 (물리 시간) 흔들림
                self.next_pp += self.T["pp_period"] * (float(np.clip(np.exp(self.rng.normal(-0.5 * jit * jit, jit)), 0.4, 2.4)) if jit > 0 else 1.0)
            if self.T.get("act_delay", 0.0) > 0:
                pend = getattr(self, "_pend", [])
                while pend and pend[0][0] <= tk:
                    self._applied = pend.pop(0)[1]
                self.cmd = getattr(self, "_applied", (0.0, 0.0))
            o, _, _, _ = g.env.step(np.array([[self.cmd[0], self.cmd[1]]], dtype=np.float64))
            n = k + 1
            if o["collisions"][0]:
                break
        g.last_obs = o
        self.t += 10.0 * g.substeps
        self.env.hist.append((self.cmd[1], self.cmd[0]))
        agent = g.env.sim.agents[0]
        collided = bool(o["collisions"][0])
        from step_mppi.env.gym_env import StepInfo
        return StepInfo(collided=collided, collision_kind=agent.collision_kind if collided else None, physics_steps=n)


def evaluate(world: World, planner: Planner, pp: PurePursuit, seed: int, laps: int = 10,
             max_lap_time: float = 60.0, count: int = 9, callback=None, verbose: bool = False) -> dict:
    rl, dt = world.raceline, world.dt
    env = PlannerEnv(world, seed=seed)
    mu_s = MU_SCALE
    if MU_RAND is not None:
        mu_s *= float(np.random.default_rng(seed + 4242).uniform(*MU_RAND))
    if mu_s != 1.0:                                      # 강건성 시험: 노면 마찰 배율 (gym 차만, teacher 모델은 그대로)
        for ag in env.gym.env.sim.agents:
            ag.params = dict(ag.params, mu=ag.params["mu"] * mu_s)
    sampler = world.layout_sampler(seed, count) if count > 0 else _NoObstacles()
    planner.gen.manual_seed(seed)
    start = rl.interpolate(torch.tensor([rl.length - START_BACK]))
    pose = (float(start["x"]), float(start["y"]), float(start["psi"]))
    if START_POSE is not None:                          # ROS 처럼 맵 원점 등 임의 출발 (첫 출발만)
        pose = tuple(START_POSE)
    layout = sampler.sample()
    env.set_obstacles(layout.boxes)
    env.reset(pose)
    _reset_pp(pp, planner)
    timed = _TimedStep(env, pp, TIMING, seed) if TIMING else None

    records, latencies, lap_events, traj = [], [], [], []
    lap_t, progress, slow_t, t = 0.0, 0.0, 0.0, 0.0
    prev_s = float(rl.frenet(torch.tensor(pose[:2], dtype=torch.float32))[0])
    if START_POSE is not None:                          # ROS: 장애물은 결승선 (s=0) 통과 때만 다시 놓임 → 첫 배치는 선까지 + 한 바퀴
        progress = prev_s - rl.length
    while len(records) < laps:
        obs = env.observe()
        t0 = time.perf_counter()
        if timed is None:
            steer, speed, info = act(planner, pp, obs)
            latencies.append((time.perf_counter() - t0) * 1e3)
            step = env.step(steer, speed, getattr(pp, "last_target", None) if HIST_TARGET else None)
        else:
            obs_p = predict_obs(obs, TIMING.get("predict", 0.0) / 1e3, world.beam_angles, world.max_range)
            xy_p, v_p = planner.plan(obs_p)
            latencies.append((time.perf_counter() - t0) * 1e3)
            step = timed.step(xy_p, v_p, obs_p)
            steer, speed = timed.cmd
            info = {"path_xy": xy_p, "path_v": v_p}
        t += dt
        lap_t += dt
        x = env.state()
        s_now = float(rl.frenet(torch.tensor(x[:2], dtype=torch.float32))[0])
        progress += (s_now - prev_s + rl.length / 2) % rl.length - rl.length / 2
        prev_s = s_now
        traj.append([t, x[0], x[1], x[3], steer, speed, len(records), x[5], x[6]])     # … yaw rate, 슬립

        event = (step.collision_kind or "wall") if step.collided else None
        slow_t = slow_t + dt if x[3] < 0.1 else 0.0
        if event is None and slow_t >= 5.0:
            event = "stuck"
        if callback is not None:
            callback({"t": t, "lap": len(records) + 1, "lap_t": lap_t, "state": x, "obs": obs, "info": info,
                      "planner": planner, "boxes": layout.boxes, "event": event, "records": records,
                      "scan_raw": env.gym.scan(), "steer": steer, "speed": speed})
        if event is not None:
            lap_events.append({"kind": event, "t": round(t, 2), "x": round(x[0], 2), "y": round(x[1], 2),
                               "s": round(s_now, 2)})
            ahead = 1.0 if event != "stuck" else 2.0
            j = (_recovery_index(rl, x[:2], layout.boxes, count, ahead) if count > 0 else
                 (int(rl.nearest_index(torch.tensor(x[:2], dtype=torch.float32))) + int(ahead / rl.ds)) % rl.n)
            old_s = s_now
            env.reset((float(rl.x[j]), float(rl.y[j]), float(rl.psi[j])))
            _reset_pp(pp, planner)
            if timed is not None:
                timed.reset()
            prev_s = float(rl.s[j])
            progress += (prev_s - old_s + rl.length / 2) % rl.length - rl.length / 2
            slow_t = 0.0
        if lap_t > max_lap_time and not any(e["kind"] == "timeout" for e in lap_events):
            lap_events.append({"kind": "timeout", "t": round(t, 2), "x": round(x[0], 2), "y": round(x[1], 2),
                               "s": round(s_now, 2)})
        if progress >= rl.length or lap_t > 3 * max_lap_time:
            records.append(LapRecord(lap=len(records) + 1, time=round(lap_t, 3), events=lap_events))
            if verbose:
                print(f"[eval seed {seed}] lap {len(records)} {lap_t:.2f}s events={[e['kind'] for e in lap_events]}",
                      flush=True)
            progress = progress - rl.length if progress >= rl.length else 0.0
            lap_t, lap_events = 0.0, []
            layout = sampler.sample()
            env.set_obstacles(layout.boxes)
    env.set_obstacles([])
    res = summarize(records, latencies)
    res["seed"] = seed
    res["traj"] = traj
    return res


def collect(world: World, planner: Planner, pp: PurePursuit, n: int, seed: int, stride: int = 4,
            episode_steps: int = 300, count: int = 9, speed_range=(0.0, 6.0)):
    """현재 planner로 Gym을 몰면서 stride 스텝마다 상태 저장. 충돌하면 무작위 레이스라인 위치에서 재시작
    (충돌 직전 상태 = 정책이 틀리는 상태가 풀에 들어감)."""
    rl = world.raceline
    rng = np.random.default_rng(seed)
    env = PlannerEnv(world, seed=seed)
    sampler = world.layout_sampler(seed + 1, count)
    rows, boxes = [], []

    def start():
        layout = sampler.sample()
        env.set_obstacles(layout.boxes)
        i = int(rng.integers(rl.n))
        env.reset((float(rl.x[i]), float(rl.y[i]), float(rl.psi[i])), v=float(rng.uniform(*speed_range)))
        _reset_pp(pp, planner)
        return layout

    layout, t = start(), 0
    while len(rows) < n:
        obs = env.observe()
        if t % stride == 0:
            rows.append(obs)
            boxes.append(layout.boxes)
        steer, speed, _ = act(planner, pp, obs)
        info = env.step(steer, speed)
        t += 1
        if info.collided or t >= episode_steps:
            layout, t = start(), 0
    env.set_obstacles([])
    return rows, boxes


def summary_line(results: list[dict]) -> dict:
    laps = sum(r["laps"] for r in results)
    n_clean = sum(round(r["success_rate"] * r["laps"]) for r in results)
    lap_s = [l["time"] for r in results for l in r["lap_records"] if l["clean"]]
    return {"success": round(n_clean / max(laps, 1), 3), "laps": laps,
            "mean_clean_lap_s": round(float(np.mean(lap_s)), 3) if lap_s else None,
            "obstacle": sum(r["collisions_obstacle"] for r in results),
            "wall": sum(r["collisions_wall"] for r in results),
            "stuck": sum(r["stuck"] for r in results), "timeouts": sum(r["timeouts"] for r in results),
            "latency_ms": round(float(np.mean([r["latency_ms_mean"] for r in results])), 2)}


def main():
    from train import load_planner

    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--seeds", type=int, nargs="+", default=[2026, 7])
    ap.add_argument("--laps", type=int, default=10)
    ap.add_argument("--mode", default="mppi", choices=["mppi", "mean"])
    ap.add_argument("--pp", nargs="*", default=[], help="PP 파라미터 덮어쓰기 key=value")
    ap.add_argument("--out", default=None)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--obstacles", type=int, default=9, help="랩마다 놓을 장애물 수 (0 = 장애물 없음)")
    ap.add_argument("--sigma-min", type=float, nargs=2, default=None, help="샘플링 σ 하한 덮어쓰기 (θ, v)")
    ap.add_argument("--lam", type=float, default=None, help="MPPI 온도 λ 덮어쓰기")
    ap.add_argument("--map", default=None, help="주행할 맵 (기본: 학습 설정의 첫 맵)")
    ap.add_argument("--gap", action="store_true", help="그룹 선택 MPPI (gap_select.py): 장애물 좌/우 그룹별 평균 후 최선")
    ap.add_argument("--hold-bonus", type=float, default=1.0, help="직전 선택 그룹 cost 가산점")
    ap.add_argument("--anc", type=float, nargs="*", default=None,
                    help="Biased-MPPI 보조 후보: 레이스라인 횡 오프셋 목록 [m] (예: 0 0.35 -0.35 0.7 -0.7)")
    ap.add_argument("--anc-ramp", type=float, default=2.0, help="보조 후보 B-spline 전이 길이 [m]")
    ap.add_argument("--anc-v", type=float, nargs="*", default=[1.0], help="보조 후보 속도 배율 목록 (레이스라인 속도 ×)")
    ap.add_argument("--refine", type=int, nargs=2, default=None, metavar=("M", "K2"),
                    help="다중 모드 재샘플: 1단계 그룹 cost 상위 M 개 평균 주위에서 K2 개 더 샘플 후 다시 그룹 선택")
    ap.add_argument("--latency", type=float, nargs=2, default=None, metavar=("MEAN_MS", "STD_MS"),
                    help="ROS 타이밍 흉내: 경로 지연 가우시안 [ms] + PP 40 Hz 비동기 추종 (기본: 끔 = 동기식)")
    ap.add_argument("--predict", type=float, default=0.0, help="--latency 일 때 지연 보상: 이 시간 [ms] 뒤 자세로 예측해 계획")
    ap.add_argument("--ctrl", default="pp", choices=["pp", "teacher"], help="컨트롤러: pp = C++ PP 포팅, teacher = 제어 MPPI (특권 정보)")
    ap.add_argument("--ctrl-opt", nargs="*", default=[], help="teacher 파라미터 key=value (예: K=1024 H=40 w_prog=6)")
    ap.add_argument("--ctrl-device", default="cuda", help="teacher 계산 장치")
    ap.add_argument("--mu-scale", type=float, default=1.0, help="gym 노면 마찰 배율 (강건성 시험)")
    ap.add_argument("--pp-jitter", type=float, default=0.0, help="제어 틱 간격 log-정규 σ (ROS gym_bridge 의 불규칙한 물리 스텝 흉내, 예 0.45)")
    ap.add_argument("--act-delay", type=float, default=0.0, help="명령 적용 지연 [ms] + U(0,10) (ROS 브리지 흉내, 0 = 즉시)")
    ap.add_argument("--save-traj", default=None, help="시드별 궤적 저장 (.npz: t x y v steer speed lap r beta)")
    ap.add_argument("--mu-rand", type=float, nargs=2, default=None, help="시드마다 마찰 배율 U(lo, hi) 추가 (domain randomization)")
    ap.add_argument("--start-pose", type=float, nargs=3, default=None, help="첫 출발 자세 (ROS sim.yaml sx sy stheta = 0 0 0)")
    ap.add_argument("--start-back", type=float, default=1.5, help="출발·랩 경계가 출발선 몇 m 뒤 (0.5 = race_manager 제외 구역 안, ROS 처럼 재배치 때 차 앞에 장애물 안 생김)")
    ap.add_argument("--student", default=None, help="2단계 student: 체크포인트 경로 또는 none (= teacher 가 몰고 기록만)")
    ap.add_argument("--student-beta", type=float, default=0.0, help="DAgger: 틱마다 teacher 명령 실행 확률")
    ap.add_argument("--record", default=None, help="student 입력 + teacher 라벨 저장 (.npz)")
    ap.add_argument("--ppo-sigma", nargs="+", default=None, help="3단계 PPO 수집: 탐색 σ (정규화 조향, 속도) 또는 ckpt (체크포인트의 학습된 logstd)")
    ap.add_argument("--ppo-record", default=None, help="PPO 전이 저장 (.npz)")
    ap.add_argument("--path-perturb", type=float, default=0.0, help="student 틱당 '장애물 관통 경로' 외란 시작 확률 (1~2.5 s 지속)")
    ap.add_argument("--path-flip", type=float, default=0.0, help="--path-perturb 구간 중 '좌우 흔들림' 외란 비율 (나머지는 장애물 쪽 당김)")
    ap.add_argument("--stop-perturb", type=float, default=0.0, help="student 틱당 강제 정지 외란 확률 (재출발 학습/평가)")
    ap.add_argument("--grid-reward", action="store_true", help="PPO 기록에 격자 지도 보상 항목 추가 (추종 오차, 차체 여유, 경로 안전)")
    ap.add_argument("--pp-hz", type=float, default=40.0, help="--latency 일 때 PP 주기 [Hz] (C++ controller_manager 40 Hz)")
    ap.add_argument("--noise", default=None, help="샘플링 노이즈 덮어쓰기 (예: bspline5_vshift, 기본: 학습 config)")
    ap.add_argument("--spline-mode", default=None, choices=["none", "pre", "post", "post_best"],
                    help="B-spline: pre = 샘플마다 비용 전 / post = 확정 경로만 / post_best (기본: 학습 config planner.spline)")
    ap.add_argument("--spline-ctrl", type=int, default=None, help="B-spline 제어점 수")
    ap.add_argument("--spline-lam", type=float, default=None, help="B-spline 2차 차분 벌점 λ")
    ap.add_argument("--spline-dense", type=int, default=None, choices=[0, 1], help="1 = PP 에 촘촘한 점")
    ap.add_argument("--spline-origin", type=int, default=None, choices=[0, 1], help="1 = θ 맞춤에 차 위치 (r=0, θ=0) 포함")
    ap.add_argument("--spline-step", type=float, default=None, help="dense 출력 점 간격 [m] (기본 0.15)")
    ap.add_argument("--spline-smooth-v", type=int, default=None, choices=[0, 1], help="1 = 속도도 B-spline")
    ap.add_argument("--hold-mode", default="exact", choices=["exact", "partial", "frac", "soft"], help="직전 그룹 유지 방식 (gap_select)")
    ap.add_argument("--hold-tau", type=float, default=0.1, help="hold_mode soft: 경로 유사도 폭 τ [m²]")
    ap.add_argument("--hold-world", action="store_true", help="직전 경로를 지금 차 기준으로 옮겨 그룹 비교")
    ap.add_argument("--gap-jump", type=float, default=0.3, help="덩어리 경계: 이웃 빔 거리 차 [m]")
    ap.add_argument("--controller", default=None, choices=["python", "cpp_pp"], help="PP 종류 (기본: 학습 설정)")
    ap.add_argument("--cpp", nargs="*", default=[], help="C++ PP 포팅판 파라미터 덮어쓰기 key=value (CppPPParams)")
    ap.add_argument("--cost-w", nargs="*", default=[], help="PathCost 가중치 덮어쓰기 name=value (기존 항만)")
    ap.add_argument("--cost-p", nargs="*", default=[], help="PathCost 파라미터(속성) 덮어쓰기 name=value (기존 값만)")
    ap.add_argument("--device", default="cpu", help="model/cost 계산 장치 (cuda = GPU, GPU용 torch 필요: venvs/torch_gpu/gpy)")
    ap.add_argument("--K", type=int, default=None, help="MPPI 샘플 수 덮어쓰기")
    ap.add_argument("--v-center", default="none", choices=["none", "shift", "shift_clear", "shift_rl", "raceline", "max"],
                    help="샘플 중심 속도: shift = 모델 평균 + v-shift, raceline = 레이스라인 × v-scale, max = max(모델, 레이스라인 × v-scale) + v-shift")
    ap.add_argument("--v-shift", type=float, default=0.0)
    ap.add_argument("--v-out", default="none", choices=["none", "const"], help="내보내는 경로 속도: const = 모든 점 --v-out-value (PP 가 속도 결정)")
    ap.add_argument("--v-out-value", type=float, default=10.0)
    ap.add_argument("--hist-target", action="store_true", help="모델 명령 이력에 PP 의 모양 바꾸기 전 목표 속도를 넣음")
    ap.add_argument("--acc-mode", default="none", choices=["none", "zero", "noise"], help="모델 가속도 입력 시험")
    ap.add_argument("--acc-noise", type=float, default=0.0, help="acc-mode noise 표준편차 [m/s²]")
    ap.add_argument("--v-scale", type=float, default=1.0)
    ap.add_argument("--clear-d", type=float, nargs=2, default=[2.0, 4.0], help="shift_clear / shift_rl: 막힌 거리 d0 d1 [m]")
    ap.add_argument("--obs-only", action="store_true", help="shift_clear / obs_vcap 막힘 판정에 작은 라이다 덩어리만 (벽 무시)")
    ap.add_argument("--small-ext", type=float, default=0.8, help="obs-only: 장애물로 보는 덩어리 양 끝 거리 상한 [m]")
    ap.add_argument("--clear-r", type=float, default=None, help="shift_clear 경로 막힘 판정 거리 [m] (기본 collision_margin)")
    ap.add_argument("--obs-r", type=float, default=0.35, help="레이스라인 점 막힘 판정 라이다 거리 [m]")
    ap.add_argument("--obs-vcap", type=float, nargs=3, default=None, help="v_obs a margin: 레이스라인 막힘 거리로 출력 속도 상한")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    world, model, cost, log_lam, pp, ck, cfg = load_planner(Path(a.run), a.ckpt, a.pp, map_name=a.map,
                                                            controller=a.controller)
    if a.cpp:
        from train import make_pp
        cfg["cpp_pp"] = dict(cfg.get("cpp_pp", {})) | {k: yaml.safe_load(v) for k, v in (kv.split("=") for kv in a.cpp)}
        pp = make_pp(cfg, world)
    for kv in a.cost_w:
        k, v = kv.split("=")
        cost.w[cost.features.index(k)] = float(v)
    for kv in a.cost_p:
        k, v = kv.split("=")
        assert hasattr(cost, k), f"PathCost에 {k} 없음"
        setattr(cost, k, yaml.safe_load(v))
    if a.lam is not None:
        log_lam = torch.tensor(float(np.log(a.lam)))
    sigma_min = a.sigma_min if a.sigma_min is not None else cfg["planner"].get("sigma_min")
    planner = Planner(model, cost, log_lam, a.K or cfg["planner"]["K_eval"], mode=a.mode, sigma_min=sigma_min,
                      noise=a.noise or cfg["planner"].get("noise", "iid"),
                      selector=GapSelector(cost.radii, world.beam_angles, a.gap_jump, a.hold_bonus) if a.gap else None,
                      device=a.device)
    planner.v_center, planner.v_shift, planner.v_scale = a.v_center, a.v_shift, a.v_scale
    planner.clear_d0, planner.clear_d1 = a.clear_d
    planner.obs_r, planner.obs_vcap, planner.clear_r = a.obs_r, a.obs_vcap, a.clear_r
    planner.obs_only, planner.small_ext = a.obs_only, a.small_ext
    if planner.selector is not None:
        planner.selector.hold_mode, planner.selector.hold_world = a.hold_mode, a.hold_world
        planner.selector.hold_tau = a.hold_tau
    spec = dict(cfg["planner"].get("spline") or {})
    for k, v in (("mode", a.spline_mode), ("n_ctrl", a.spline_ctrl), ("lam", a.spline_lam), ("dense", a.spline_dense),
                 ("origin", a.spline_origin), ("smooth_v", a.spline_smooth_v), ("dense_step", a.spline_step)):
        if v is not None:
            spec[k] = v
    configure_spline(planner, spec)
    planner.refine = tuple(a.refine) if a.refine else None
    if a.anc is not None:
        planner.anc = {"offsets": a.anc, "ramp": a.anc_ramp, "vscales": a.anc_v}
    planner.v_out, planner.v_out_value = a.v_out, a.v_out_value
    planner.acc_mode, planner.acc_noise = a.acc_mode, a.acc_noise
    global HIST_TARGET, TIMING, START_BACK
    HIST_TARGET = a.hist_target
    START_BACK = a.start_back
    global START_POSE, MU_SCALE, MU_RAND
    START_POSE = a.start_pose
    MU_SCALE = a.mu_scale
    MU_RAND = a.mu_rand
    if a.latency is not None:
        TIMING = {"mean": a.latency[0], "std": a.latency[1], "pp_period": 1e3 / a.pp_hz, "predict": a.predict, "jitter": a.pp_jitter, "act_delay": a.act_delay}
    global CTRL
    if a.ctrl == "teacher":
        assert a.latency is not None, "--ctrl teacher 는 --latency 모드에서만"
        from ctrl_teacher import CtrlTeacher
        veh = yaml.safe_load(open(Path(__file__).resolve().parent / "configs/step_mppi/default.yaml"))["vehicle"]
        opt = {k: yaml.safe_load(v) for k, v in (kv.split("=") for kv in a.ctrl_opt)}
        CTRL = CtrlTeacher(veh, device=a.ctrl_device, dt_c=1.0 / a.pp_hz, **opt)
    global STUDENT
    if a.student is not None:
        assert CTRL is not None, "--student 는 --ctrl teacher 와 같이 (라벨·특권 입력)"
        net = None
        if a.student != "none":
            from student_ctrl import load_student
            net = load_student(a.student)
        global STOP_PERTURB, PATH_PERTURB, PATH_FLIP
        STOP_PERTURB, PATH_PERTURB, PATH_FLIP = a.stop_perturb, a.path_perturb, a.path_flip
        STUDENT = {"net": net, "beta": a.student_beta, "record": [] if a.record else None}
        if a.ppo_sigma is not None:
            if a.ppo_sigma == ["ckpt"]:
                sig = np.exp(np.asarray(torch.load(a.student, map_location="cpu", weights_only=False)["logstd"], np.float64)).reshape(-1)
            else:
                sig = np.array([float(x) for x in a.ppo_sigma])
            STUDENT["ppo"] = {"sigma": sig, "rec": []}
            if a.grid_reward:
                from grid_reward import GridMap
                STUDENT["ppo"]["grid"] = GridMap(world.sim_cfg.paths.sim_map_stem)
    results = []
    TRAJ = {}
    for s in a.seeds:
        r = evaluate(world, planner, pp, s, a.laps, count=a.obstacles, verbose=True)
        tr = np.asarray(r.pop("traj"))
        if a.save_traj:
            TRAJ[str(s)] = tr
        r["steer_jitter"] = float(np.abs(np.diff(tr[:, 4])).mean())     # 스텝당 |Δ조향| 평균 [rad]
        results.append(r)
    if STUDENT is not None and STUDENT.get("ppo") is not None and a.ppo_record:
        R = STUDENT["ppo"]["rec"]
        if R:
            R[-1][6] = max(R[-1][6], 2)                              # 2 = 잘림 (마지막, 끝 아님)
        Path(a.ppo_record).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(a.ppo_record, scan=np.stack([r[0] for r in R]), vec=np.stack([r[1] for r in R]),
                            priv=np.stack([r[2] for r in R]), act=np.stack([r[3] for r in R]),
                            logp=np.array([r[4] for r in R], np.float32), s=np.array([r[5] for r in R], np.float32),
                            done=np.array([r[6] for r in R], np.int8), L=float(world.raceline.length),
                            **({"trk": np.array([r[7] for r in R], np.float32), "marg": np.array([r[8] for r in R], np.float32),
                                "valid": np.array([r[9] for r in R], np.int8)} if len(R[0]) > 7 else {}))
    if STUDENT is not None and a.record:
        R = STUDENT["record"]
        Path(a.record).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(a.record, scan=np.stack([r[0] for r in R]), vec=np.stack([r[1] for r in R]),
                            y=np.stack([r[2] for r in R]))
    sel = planner.selector
    extra = {"steer_jitter": round(float(np.mean([r["steer_jitter"] for r in results])), 4)}
    if planner.obs_vcap is not None:
        extra["cap_frac"] = round(planner.n_cap_steps / max(planner.n_plan_steps, 1), 4)
    if TIMING:
        extra["timing"] = TIMING
    if planner.anc:
        extra["anc"] = planner.anc
    if planner.refine:
        extra["refine"] = planner.refine
    if CTRL is not None:
        extra["ctrl"] = {"teacher": a.ctrl_opt}
    if STUDENT is not None:
        extra["student"] = {"ckpt": a.student, "beta": a.student_beta, "n_rec": len(STUDENT["record"] or [])}
    if getattr(planner, "sig_n", 0):
        extra["model_sigma"] = [round(float(q), 4) for q in planner.sig_sum / planner.sig_n]
    if planner.spline_mode != "none" or planner.spline_dense:
        extra["spline"] = spec
        if planner.n_post:
            extra["post_pick"] = round(planner.n_post_pick / planner.n_post, 4)
    if sel is not None:
        extra |= {"group_switch": sel.n_switch, "multi_frames": sel.n_multi,
                  "switch_rate": round(sel.n_switch / max(sel.n_multi, 1), 4)}
    line = summary_line(results) | extra | {"cpp": cfg.get("cpp_pp", {}), "cost_w": a.cost_w, "cost_p": a.cost_p, "K": planner.K, "map": world.map_name, "ckpt": ck.name, "controller": cfg.get("controller", "python"), "pp": cfg["pp"], "mode": a.mode, "sigma_min": sigma_min,
            "gap": a.gap, "hold_bonus": a.hold_bonus if a.gap else None, "hold_mode": a.hold_mode, "hold_world": a.hold_world,
            "v_center": a.v_center, "v_shift": a.v_shift, "v_scale": a.v_scale, "v_out": a.v_out, "v_out_value": a.v_out_value,
                                    "lam": float(log_lam.exp())}
    print(json.dumps(line))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        if a.save_traj:
            np.savez_compressed(a.save_traj, **TRAJ)
        with open(a.out, "w") as f:
            json.dump({"summary": line, "per_seed": results}, f, indent=1)


if __name__ == "__main__":
    main()
