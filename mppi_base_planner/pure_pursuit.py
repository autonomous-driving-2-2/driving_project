"""Planner 경로를 따라가는 Pure Pursuit (race_stack L1 컨트롤러 방식 + 곡률 적응).

race_stack L1: L1 = q_l1 + m_l1·v, [t_clip_min, t_clip_max]로 자름, 조향 = atan(2·휠베이스·sin η / L1).
이전 race_stack 튜닝 최적값 m_l1 = 0.4, q_l1 = 0.14, t_clip 1~5 m 에서 시작.

추가한 적응:
  * 곡률: 앞쪽 경로 점까지의 원호 곡률 최대값 κ가 크면 L1을 1/(1 + kappa_gain·κ) 로 줄여 코너·회피 경로를 덜 질러감
  * 속도: 경로 위 speed_la_t·v [m] 앞 지점의 v를 속도 명령으로 (race_stack speed_lookahead와 같은 역할),
          또는 pid_inverse: 경로의 계획 가속도를 Gym 속도 PID가 실제로 내도록 명령을 역산

경로는 라이다 좌표계 (원점 = 라이다). Pure Pursuit 기하는 뒷바퀴 축 기준이라 x를 rear_offset만큼 민다.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class PPParams:
    q_l1: float = 0.14
    m_l1: float = 0.4
    t_clip_min: float = 1.0
    t_clip_max: float = 5.0
    kappa_gain: float = 0.0        # 0이면 곡률 적응 끔
    kappa_window: float = 1.5      # L1의 몇 배 거리까지 앞쪽 곡률을 볼지
    kappa_min_dist: float = 1.0    # 이보다 가까운 경로 점은 곡률 계산에서 제외 (가까운 링은 간격이 짧아 노이즈)
    l1_min: float = 1.0            # 곡률 적응 후 최소 L1 [m]
    speed_mode: str = "lookahead"  # lookahead: 경로 앞 지점 속도를 그대로 명령
                                   # pid_inverse: 경로의 계획 가속도를 Gym PID가 내도록 명령을 역산
    accel_dist: float = 1.0        # pid_inverse: 계획 가속도 a = (v_L² − v0²)/(2L) 의 L [m]
    kp_up: float = 4.755           # Gym PID 속도 이득 (가속) = 10·a_max / v_max
    kp_dn: float = 19.02           # Gym PID 속도 이득 (감속) = 10·a_max / |v_min|
    a_max: float = 9.51
    speed_la_t: float = 0.2        # lookahead: 속도 명령을 읽을 지점 = speed_la_t·v 만큼 경로 앞 [m]
    speed_scale: float = 1.0
    steer_speed_gain: float = 0.0  # 큰 조향일수록 속도를 1/(1 + gain·|δ|) 로 줄임
    wheelbase: float = 0.33
    rear_offset: float = 0.27 + 0.17145   # 라이다 → 뒷바퀴 축 거리
    steer_max: float = 0.4189


class PurePursuit:
    def __init__(self, params: PPParams | None = None, **kw):
        self.p = params or PPParams(**kw)

    def __call__(self, path_xy: np.ndarray, path_v: np.ndarray, v_now: float):
        """path_xy (n, 2) 라이다 기준 경로 점, path_v (n,) 목표 속도 → (조향, 속도, info)."""
        p = self.p
        verts = np.vstack([np.zeros((1, 2)), path_xy])
        speeds = np.concatenate([path_v[:1], path_v])
        seg = np.linalg.norm(np.diff(verts, axis=0), axis=1)
        arc = np.concatenate([[0.0], np.cumsum(seg)])

        l1 = float(np.clip(p.q_l1 + p.m_l1 * v_now, p.t_clip_min, p.t_clip_max))
        kappa = 0.0
        if p.kappa_gain > 0:
            # 차(헤딩에 접함)에서 각 경로 점까지 잇는 원호의 곡률 2·sin(θ)/r 중 최대값 (r ∈ [kappa_min_dist, window·L1])
            r = np.linalg.norm(path_xy, axis=1)
            sel = (r >= p.kappa_min_dist) & (arc[1:] <= p.kappa_window * l1)
            if sel.any():
                kappa = float(np.max(2.0 * np.abs(path_xy[sel, 1]) / r[sel] ** 2))
            l1 = max(p.l1_min, l1 / (1.0 + p.kappa_gain * kappa))

        # 뒷바퀴 축 기준으로 옮기고, 축에서 거리 L1인 경로 위 점(바깥으로 처음 넘어가는 지점)을 찾는다
        rv = verts + np.array([p.rear_offset, 0.0])
        dist = np.linalg.norm(rv, axis=1)
        target = None
        for i in range(len(rv) - 1):
            if dist[i + 1] >= l1:
                target = self._circle_hit(rv[i], rv[i + 1], l1)
                break
        if target is None:   # 경로 전체가 L1 안쪽: 마지막 선분 방향으로 연장
            a, b = rv[-2], rv[-1]
            target = self._circle_hit(a, b, l1, t_max=1e6)
        eta = np.arctan2(target[1], target[0])
        steer = float(np.clip(np.arctan(2.0 * p.wheelbase * np.sin(eta) / l1), -p.steer_max, p.steer_max))

        if p.speed_mode == "pid_inverse":
            # 경로가 계획한 가속도를 읽고, Gym PID (a = kp·(명령 − v)) 가 그 가속도를 내도록 명령을 역산
            L = min(p.accel_dist, arc[-1])
            v_L = float(np.interp(L, arc, speeds)) * p.speed_scale
            a = float(np.clip((v_L ** 2 - v_now ** 2) / (2.0 * max(L, 1e-3)), -p.a_max, p.a_max))
            speed = v_now + a / (p.kp_up if a >= 0 else p.kp_dn)
        else:
            s_v = min(p.speed_la_t * v_now, arc[-1])
            speed = float(np.interp(s_v, arc, speeds)) * p.speed_scale
        speed = max(0.0, speed / (1.0 + p.steer_speed_gain * abs(steer)))
        return steer, speed, {"l1": l1, "kappa": kappa, "target": target - np.array([p.rear_offset, 0.0])}

    @staticmethod
    def _circle_hit(a: np.ndarray, b: np.ndarray, r: float, t_max: float = 1.0) -> np.ndarray:
        """선분 a→b (t∈[0, t_max]) 위에서 원점과 거리 r인 점 중 t가 큰 쪽. 없으면 b."""
        d = b - a
        A = float(d @ d)
        if A < 1e-12:
            return b
        B, C = 2.0 * float(a @ d), float(a @ a) - r * r
        disc = B * B - 4 * A * C
        if disc < 0:
            return b
        t = (-B + np.sqrt(disc)) / (2 * A)
        return a + np.clip(t, 0.0, t_max) * d
