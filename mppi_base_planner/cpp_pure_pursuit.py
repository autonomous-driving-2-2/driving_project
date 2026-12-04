"""race_stack C++ PP(controller_cpp, #7_connect_cpp_pp + 곡률 감속 완화판)를 Gym 학습/평가용으로 옮긴 것.

원본: race_stack controller_cpp/src/pp.cpp + patches/cpp_pp.patch (PP_Controller::main_loop, state = GB_TRACK 경로만).
파라미터: stack_master config/NUC2/l1_params.yaml (m_l1 0.35), wheelbase = NUC2 sim lf + lr.
경로 → 웨이포인트 변환: #7 mppi_planner/ros_node.py 의 local_waypoints (--cpp-pp 모드에서 /local_waypoints 로 내는 것).

ROS와 다른 점 (Gym 제어 주기 0.05 s에 맞춤):
  - ROS에서 C++ PP는 40 Hz, planner는 20 Hz. 여기서는 둘 다 0.05 s마다 한 번 (PP가 매번 새 경로를 봄).
  - acc_now: ROS는 IMU linear_acceleration.x 최근 10개. 여기서는 차 기준 가속도 ax 최근 10 스텝.
  - 경로가 퇴화(점 겹침 등)해 웨이포인트를 못 만들면 ROS처럼 직전 웨이포인트를 그대로 씀.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class CppPPParams:
    t_clip_min: float = 0.1
    t_clip_max: float = 6.0
    m_l1: float = 0.35
    q_l1: float = 0.04
    speed_lookahead: float = 0.0
    lat_err_coeff: float = 0.1
    acc_scaler_for_steer: float = 1.1
    dec_scaler_for_steer: float = 1.0
    start_scale_speed: float = 4.0
    end_scale_speed: float = 5.0
    downscale_factor: float = 0.05
    speed_lookahead_for_steer: float = 0.0
    wheelbase: float = 0.15875 + 0.17145
    lidar_offset: float = 0.27          # 경로(라이다 기준) → base_link 기준
    # speed_limit_preview_curvature (완화판 상수)
    max_lat_acc: float = 8.0
    brake_decel: float = 4.0
    response_time: float = 0.2
    distance_margin: float = 0.3
    curvature_eps: float = 1e-6
    curvature_base: float = 0.5
    steer_rate_limit: float = 0.42
    # 속도 명령 모양 (시뮬 P 속도제어 지연 보상): none = 목표 속도 그대로
    #   bang  : 목표 > 현재 + deadband → cmd_vmax, 목표 < 현재 − deadband → 0, 그 사이는 목표 그대로
    #   boost : 목표 + gain_up·(목표 − 현재) (가속 쪽), 목표 + gain_down·(목표 − 현재) (감속 쪽), 0..cmd_vmax 로 자름
    cmd_mode: str = "none"
    cmd_vmax: float = 12.0
    cmd_deadband: float = 0.2
    cmd_gain_up: float = 2.0
    cmd_gain_down: float = 0.0


def local_waypoints(xy, speeds, pose, offset):
    """#7 ros_node.local_waypoints 와 같은 계산. 반환 (N, 8): x, y, vx, share, s, kappa, psi, ax (C++ WpRow 순서)."""
    xy = np.asarray(xy, dtype=float)
    speeds = np.asarray(speeds, dtype=float)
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
    # share(d_left/d_right 비율), ax 는 ros_node가 채우지 않음 → Wpnt 기본값 0
    return np.column_stack([points[:, 0], points[:, 1], np.maximum(0., speed), np.zeros(n), distance,
                            curvature, psi, np.zeros(n)])


def _clip(x, lo, hi):
    return min(max(x, lo), hi)


class CppPurePursuit:
    """act()가 관측 전체를 넘겨 부름: pp(path_xy, path_v, obs) → (steer, speed, info)."""

    needs_obs = True

    def __init__(self, raceline, params: CppPPParams | None = None, **kw):
        self.p = params or CppPPParams(**kw)
        self.raceline = raceline        # 횡오차 = 전역 레이스라인 frenet d (ROS의 /car_state/frenet/odom)
        self.reset()

    def reset(self):
        self.curr_steer = 0.0
        self.acc_hist: deque = deque([0.0] * 10, maxlen=10)
        self.wp = None

    # ------------------------------------------------------------------ C++ 함수들
    @staticmethod
    def _nearest(pos, wp) -> int:
        return int(np.argmin((wp[:, 0] - pos[0]) ** 2 + (wp[:, 1] - pos[1]) ** 2))

    def _lookahead_point(self, distance, idx_behind, pose):
        wp, p = self.wp, self.p
        radius = max(distance, p.t_clip_min)
        cy, sy = math.cos(pose[2]), math.sin(pose[2])
        fallback = (pose[0], pose[1])
        n = len(wp)
        for i in range(max(0, idx_behind - 1), n):
            ax, ay = wp[i, 0] - pose[0], wp[i, 1] - pose[1]
            if ax * cy + ay * sy > 0.0:
                fallback = (wp[i, 0], wp[i, 1])
            if i + 1 >= n:
                break
            dx, dy = wp[i + 1, 0] - wp[i, 0], wp[i + 1, 1] - wp[i, 1]
            a = dx * dx + dy * dy
            if a < 1e-12:
                continue
            b = 2.0 * (ax * dx + ay * dy)
            c = ax * ax + ay * ay - radius * radius
            disc = b * b - 4.0 * a * c
            if disc < 0.0:
                continue
            t = (-b + math.sqrt(disc)) / (2.0 * a)
            if t < 0.0 or t > 1.0:
                continue
            x, y = ax + t * dx, ay + t * dy
            if x * cy + y * sy <= 0.0:
                continue
            return (pose[0] + x, pose[1] + y)
        return fallback

    def _preview_curvature(self, requested, pose, v_now):
        wp, p = self.wp, self.p
        nearest = self._nearest(pose, wp)
        n = len(wp)
        dist = np.zeros(n)
        seg = np.hypot(np.diff(wp[:, 0]), np.diff(wp[:, 1]))
        dist[nearest + 1:] = np.cumsum(seg[nearest:])
        limited = max(0.0, requested)
        reserve = max(0.0, v_now) * p.response_time + p.distance_margin
        for i in range(nearest, n):
            back = i
            while back > nearest and dist[i] - dist[back] < p.curvature_base:
                back -= 1
            fwd = i
            while fwd < n - 1 and dist[fwd] - dist[i] < p.curvature_base:
                fwd += 1
            if dist[i] - dist[back] < p.curvature_base or dist[fwd] - dist[i] < p.curvature_base:
                continue
            ax_, ay_ = wp[i, 0] - wp[back, 0], wp[i, 1] - wp[back, 1]
            bx_, by_ = wp[fwd, 0] - wp[i, 0], wp[fwd, 1] - wp[i, 1]
            la, lb, lc = math.hypot(ax_, ay_), math.hypot(bx_, by_), math.hypot(ax_ + bx_, ay_ + by_)
            if la < 1e-6 or lb < 1e-6 or lc < 1e-6:
                continue
            k = abs(2.0 * (ax_ * by_ - ay_ * bx_) / (la * lb * lc))
            if k < p.curvature_eps:
                continue
            allowed = math.sqrt(p.max_lat_acc / k + 2.0 * p.brake_decel * max(0.0, dist[i] - reserve))
            limited = min(limited, allowed)
        return limited

    def _shape_cmd(self, target, v_now):
        p = self.p
        if p.cmd_mode == "bang":
            if target > v_now + p.cmd_deadband:
                return p.cmd_vmax
            if target < v_now - p.cmd_deadband:
                return 0.0
            return target
        if p.cmd_mode == "boost":
            err = target - v_now
            g = p.cmd_gain_up if err > 0 else p.cmd_gain_down
            return min(max(target + g * err, 0.0), p.cmd_vmax)
        return target

    def _lat_err_speed(self, speed, lat_e_norm, curv_wp):
        coeff = _clip(self.p.lat_err_coeff, 0.0, 1.0)
        curv = _clip(curv_wp / 0.65, 0.0, 1.0)
        return speed * (1.0 - coeff + coeff * math.exp(-lat_e_norm * 2.0 * curv))

    def _heading_speed(self, speed, pose):
        idx = self._nearest(pose, self.wp)
        dpsi = math.atan2(math.sin(pose[2] - self.wp[idx, 6]), math.cos(pose[2] - self.wp[idx, 6]))
        err, ok, hard, smin = abs(dpsi), math.pi / 9.0, math.pi / 2.0, 0.7
        if err <= ok:
            scale = 1.0
        elif err < hard:
            scale = smin + (1.0 - smin) * (1.0 - (err - ok) / (hard - ok))
        else:
            scale = smin
        return speed * scale

    # ------------------------------------------------------------------ main_loop
    def __call__(self, path_xy, path_v, obs, wp_world=None):
        """wp_world: 이미 월드 좌표로 바꾼 웨이포인트 (ROS 타이밍 흉내: 계획 시점 자세로 변환해 둔 경로를 나중에 추종)."""
        p = self.p
        st = obs["state"]
        pose = (float(st[0]), float(st[1]), float(st[4]))       # base_link (= Gym 상태 x, y, yaw)
        v_now = float(obs["vel"][0])                             # /car_state/odom twist.linear.x
        self.acc_hist.appendleft(float(obs["acc"][0]))
        if wp_world is not None:
            self.wp = wp_world
        else:
            try:
                self.wp = local_waypoints(path_xy, path_v, pose, p.lidar_offset)
            except ValueError:
                pass
        if self.wp is None:
            return 0.0, 0.0, {"target": np.zeros(2), "l1": 0.0}
        wp = self.wp

        _, d = self.raceline.frenet(torch.tensor(pose[:2], dtype=torch.float32))
        lateral_error = abs(float(d))
        lat_e_norm = 0.5 * (_clip(lateral_error, 0.0, 0.5) / 0.5)

        # calc_L1_point
        idx_near = self._nearest(pose, wp)
        curv_wp = float(np.mean(np.abs(wp[idx_near:, 5]))) if len(wp) - idx_near > 2 else 0.0
        l1 = _clip(p.q_l1 + v_now * p.m_l1, max(p.t_clip_min, math.sqrt(2.0) * lateral_error), p.t_clip_max)
        l1_pt = self._lookahead_point(l1, idx_near, pose)

        # longitudinal (speed_lookahead = 0 → 현재 위치 최근접 웨이포인트 속도)
        vx, vy = math.cos(pose[2]) * v_now, math.sin(pose[2]) * v_now
        la = (pose[0] + vx * p.speed_lookahead, pose[1] + vy * p.speed_lookahead)
        speed = float(wp[self._nearest(la, wp), 2])
        speed = self._preview_curvature(speed, pose, v_now)
        speed = self._lat_err_speed(speed, lat_e_norm, curv_wp)
        speed = self._heading_speed(speed, pose)
        speed = max(speed, 0.0) if math.isfinite(speed) else 0.0
        self.last_target = speed                                 # 모양 바꾸기 전 목표 속도 (명령 이력 시험용)
        speed = self._shape_cmd(speed, v_now)

        # lateral
        la_s = (pose[0] + vx * p.speed_lookahead_for_steer, pose[1] + vy * p.speed_lookahead_for_steer)
        speed_for_lu = self._lat_err_speed(float(wp[self._nearest(la_s, wp), 2]), lat_e_norm, curv_wp)
        dx, dy = l1_pt[0] - pose[0], l1_pt[1] - pose[1]
        r2 = dx * dx + dy * dy
        y_left = -math.sin(pose[2]) * dx + math.cos(pose[2]) * dy
        steer = math.atan(2.0 * p.wheelbase * y_left / r2) if r2 > 1e-12 else 0.0
        mean_acc = float(np.mean(self.acc_hist))
        if mean_acc >= 1.0:
            steer *= p.acc_scaler_for_steer
        elif mean_acc <= -1.0:
            steer *= p.dec_scaler_for_steer
        sd = max(0.1, p.end_scale_speed - p.start_scale_speed)
        steer *= 1.0 - _clip((speed_for_lu - p.start_scale_speed) / sd, 0.0, 1.0) * p.downscale_factor
        steer = _clip(steer, self.curr_steer - p.steer_rate_limit, self.curr_steer + p.steer_rate_limit)
        self.curr_steer = steer

        # 시각화용 목표점: 라이다 기준 좌표 (Python PP의 info["target"]과 같은 좌표계)
        c, s = math.cos(pose[2]), math.sin(pose[2])
        tgt = np.array([c * dx + s * dy - p.lidar_offset, -s * dx + c * dy])
        return steer, speed, {"target": tgt, "l1": l1}
