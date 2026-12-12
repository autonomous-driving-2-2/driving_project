"""센서 값 → 플래너 관측 (gym 학습·평가와 ROS 노드가 같이 씀).

좌표계: 플래너의 "차 기준" = 라이다 좌표계 (원점 = 라이다 = CoG 에서 0.27 m 앞, x = 차 정면, y = 왼쪽).
경로의 θ, 라이다 빔 각도, 레이스라인 상대좌표가 모두 이 좌표계다.
"""

from __future__ import annotations

from functools import cached_property

import numpy as np
import torch

from sim.config import load_sim_cfg
from track import Raceline, to_vehicle_frame

# 모델 입력 x 정규화 스케일 (값 / scale)
NORM = {"cmd_speed": 10.0, "cmd_steer": 0.4189, "rl_xy": 5.0, "rl_v": 10.0}
OBS_KEYS = ("scan", "vel", "acc", "hist", "rl", "v0", "laser_pose", "state")


class World:
    """맵 하나의 레이스라인·라이다 설정 (에피소드와 무관). Gym 쪽 (장애물 배치, 벽 거리장) 은 쓸 때만 만든다."""

    def __init__(self, map_name: str = "hyhall12", k_raceline: int = 16, rl_spacing: float = 0.5,
                 rl_start: float = -0.5, hist_len: int = 3, race_stack: str | None = None):
        self.map_name = map_name
        self.sim_cfg = cfg = load_sim_cfg(map_name, race_stack)
        self.raceline = Raceline(cfg.paths.waypoints_path, cfg.paths.raceline_key)
        lc, n_raw = cfg.lidar, cfg.sim.num_beams
        self.first, self.last, self.max_range = lc.first_beam, lc.last_beam, float(lc.max_range)
        self.pool = (lc.last_beam - lc.first_beam) // lc.beams
        raw_angles = np.linspace(-cfg.sim.fov / 2, cfg.sim.fov / 2, n_raw)
        self.beam_angles = raw_angles[lc.first_beam:lc.last_beam].reshape(lc.beams, self.pool).mean(1).astype(np.float32)
        self.num_beams = n_raw
        self.offset = float(cfg.sim.lidar_offset)
        self.dt = float(cfg.sim.control_dt)
        self.k, self.rl_spacing, self.rl_start, self.hist_len = k_raceline, rl_spacing, rl_start, hist_len

    def pooled_scan(self, scan_raw: np.ndarray) -> np.ndarray:
        """원시 스캔 [m] → 앞쪽 빔만 min-pool (90,) [m]."""
        s = np.nan_to_num(np.asarray(scan_raw, dtype=np.float64), nan=self.max_range, posinf=self.max_range, neginf=0.0)
        s = np.clip(s, 0.0, self.max_range) / self.max_range
        s = s[self.first:self.last].reshape(-1, self.pool).min(1).astype(np.float32)
        return s * self.max_range

    def observe(self, pose, vel, scan_raw, hist, acc, v0: float | None = None, state=None) -> dict:
        """pose (x, y, yaw) 맵 기준 차 (base_link), vel (vx, vy) 차 기준 속도 → 관측 dict (numpy).

        scan (90,) 라이다 거리 [m] / vel, acc (2,) 차 기준 / hist (3, 2) 최근 명령 (속도, 조향), 오래된 것부터 /
        rl (k, 3) 라이다 기준 레이스라인 (x, y, v) / v0 지금 속력 (기본 |vel|) /
        laser_pose (3,) 맵 기준 라이다 자세 / state (7,) gym 참 상태 (있을 때만, 모델 입력 아님)
        """
        x, y, yaw = pose
        lp = np.array([x + self.offset * np.cos(yaw), y + self.offset * np.sin(yaw), yaw], dtype=np.float32)
        vel = np.asarray(vel, dtype=np.float32)
        # 레이스라인: 라이다 위치를 투영한 s0 에서 rl_start 부터 rl_spacing 간격으로 k 개
        rl = self.raceline
        lpt = torch.from_numpy(lp)
        s0, _ = rl.frenet(lpt[:2])
        q = rl.interpolate(s0 + self.rl_start + self.rl_spacing * torch.arange(self.k, dtype=torch.float32))
        ex, ey = to_vehicle_frame(q["x"], q["y"], lpt[0], lpt[1], lpt[2])
        obs = {"scan": self.pooled_scan(scan_raw), "vel": vel, "acc": np.asarray(acc, dtype=np.float32),
               "hist": np.asarray(hist, dtype=np.float32),
               "rl": torch.stack([ex, ey, q["v"]], -1).numpy().astype(np.float32),
               "v0": np.float32(np.hypot(vel[0], vel[1]) if v0 is None else v0), "laser_pose": lp}
        if state is not None:
            obs["state"] = np.asarray(state, dtype=np.float32)
        return obs

    # ------------------------------------------------------------------ gym 전용
    @cached_property
    def map(self):
        from sim.map_geometry import MapGeometry
        return MapGeometry(self.sim_cfg)

    def layout_sampler(self, seed: int, count: int = 9):
        from sim.obstacles import LayoutSampler
        p = self.sim_cfg.paths
        return LayoutSampler(p.race_stack, p.race_manager_params_path, str(p.waypoints_path), count, seed)


def stack_obs(obs_list: list[dict]) -> dict:
    return {k: torch.from_numpy(np.stack([o[k] for o in obs_list])) for k in OBS_KEYS if k in obs_list[0]}


def model_inputs(model, b: dict):
    """관측 batch (tensor dict) → (scan, x). x 는 고정 스케일로 정규화."""
    hist = b["hist"] / torch.tensor([NORM["cmd_speed"], NORM["cmd_steer"]])
    rl = b["rl"] / torch.tensor([NORM["rl_xy"], NORM["rl_xy"], NORM["rl_v"]])
    return b["scan"], model.build_x(hist, rl)


def cost_ctx(b: dict) -> dict:
    """PathCost 가 쓰는 정보 (주행 때 얻을 수 있는 것만)."""
    return {"v0": b["v0"], "raceline": b["rl"], "scan": b["scan"]}
