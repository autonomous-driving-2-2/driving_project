"""Gym 연결과 관측 만들기.

좌표계: planner의 "차 기준" = 라이다 좌표계 (원점 = 라이다 위치 = CoG에서 0.27 m 앞, x = 차 정면).
경로의 θ, 라이다 빔 각도, 레이스라인/장애물 상대좌표가 모두 이 좌표계를 쓴다.
Gym 충돌 박스도 라이다 위치가 중심이라, 경로 = 충돌 박스 중심이 지나갈 길이다.

Gym, 트랙, 장애물 배치, 맵 거리장은 step_mppi_f1tenth 코드를 그대로 불러다 쓴다 (수정 없음).
"""

from __future__ import annotations

import sys
from collections import deque
from pathlib import Path

import numpy as np
import torch

STEP_MPPI_ROOT = Path("/home/misys/forza_ws/step_mppi_f1tenth")
if str(STEP_MPPI_ROOT) not in sys.path:
    sys.path.insert(0, str(STEP_MPPI_ROOT))

from step_mppi.config import load_config  # noqa: E402
from step_mppi.env.gym_env import F110GymEnv  # noqa: E402
from step_mppi.observation.lidar import LidarProcessor  # noqa: E402
from step_mppi.track.map_geometry import MapGeometry  # noqa: E402
from step_mppi.track.obstacles import LayoutSampler  # noqa: E402
from step_mppi.track.track import Raceline, to_vehicle_frame  # noqa: E402

# 모델 입력 x 정규화 스케일 (값 / scale)
NORM = {"vel": 10.0, "acc": 10.0, "cmd_speed": 10.0, "cmd_steer": 0.4189, "rl_xy": 5.0, "rl_v": 10.0}

OBS_KEYS = ("scan", "vel", "acc", "hist", "rl", "obs", "obs_mask", "v0", "laser_pose", "state")


def load_sim_cfg():
    """Gym 물리/맵/센서 설정 (step_mppi와 동일한 값)."""
    return load_config(STEP_MPPI_ROOT / "configs/default.yaml", STEP_MPPI_ROOT / "configs/provisional_test.yaml")


class World:
    """맵·레이스라인·라이다 처리처럼 에피소드와 무관한 공용 객체."""

    def __init__(self, k_raceline: int = 16, rl_spacing: float = 0.5, rl_start: float = -0.5,
                 max_obstacle_points: int = 64, detect_threshold: float = 0.12, hist_len: int = 3):
        self.sim_cfg = cfg = load_sim_cfg()
        self.raceline = Raceline(cfg.paths.waypoints_path, cfg.paths.raceline_key)
        self.lidar = LidarProcessor(cfg)                       # 전방 720빔 → 90빔 min-pool
        self.map = MapGeometry(cfg)
        self.beam_angles = self.lidar.bin_angles.astype(np.float32)   # 90빔 각도 (라이다 기준)
        self.max_range = float(self.lidar.max_range)
        self.offset = float(cfg.sim.lidar_offset)
        self.dt = float(cfg.sim.control_dt)
        self.k, self.rl_spacing, self.rl_start = k_raceline, rl_spacing, rl_start
        self.max_pts, self.detect_threshold = max_obstacle_points, detect_threshold
        self.hist_len = hist_len
        n_raw, fov = int(cfg.sim.num_beams), float(cfg.sim.fov)
        self.fwd_angles = np.linspace(-fov / 2, fov / 2, n_raw)[self.lidar.first:self.lidar.last]

    def layout_sampler(self, seed: int, count: int = 9) -> LayoutSampler:
        c = self.sim_cfg
        return LayoutSampler(c.paths.race_stack, c.paths.race_manager_params, str(c.paths.waypoints_path), count, seed)

    def laser_pose(self, state: np.ndarray) -> np.ndarray:
        x, y, yaw = state[0], state[1], state[4]
        return np.array([x + self.offset * np.cos(yaw), y + self.offset * np.sin(yaw), yaw], dtype=np.float32)

    def observe(self, state: np.ndarray, scan_raw: np.ndarray, hist: np.ndarray, acc: np.ndarray) -> dict:
        """시뮬레이터 상태 + 원시 스캔 → 관측 dict (numpy).

        scan      (90,)    라이다 거리 [m] (min-pool)
        vel       (2,)     차 기준 속도 vx, vy
        acc       (2,)     차 기준 가속도 ax, ay
        hist      (H, 2)   최근 명령 (속도, 조향), 오래된 것부터
        rl        (k, 3)   라이다 기준 레이스라인 (x, y, v)
        obs, obs_mask      라이다 기준 장애물 점 (M, 2) / 유효 표시 (M,)
        v0                 현재 속도
        laser_pose (3,)    월드 기준 라이다 위치와 헤딩 (학습 objective용, 모델 입력 아님)
        state (7,)         시뮬레이터 상태 [x, y, δ, v, yaw, yaw_rate, β] (폐루프 학습 시작점, 모델 입력 아님)
        """
        lp = self.laser_pose(state)
        scan = self.lidar.preprocess_scan(scan_raw) * self.max_range
        v, beta = float(state[3]), float(state[6])
        vel = np.array([v * np.cos(beta), v * np.sin(beta)], dtype=np.float32)

        # 레이스라인: 라이다 위치를 투영한 s0에서 rl_start부터 spacing 간격으로 k개
        rl = self.raceline
        lpt = torch.from_numpy(lp)
        s0, _ = rl.frenet(lpt[:2])
        q = rl.interpolate(s0 + self.rl_start + self.rl_spacing * torch.arange(self.k, dtype=torch.float32))
        ex, ey = to_vehicle_frame(q["x"], q["y"], lpt[0], lpt[1], lpt[2])
        rl_ego = torch.stack([ex, ey, q["v"]], -1).numpy()

        obs, mask = self.detect_obstacles(scan_raw, lp)
        return {"scan": scan.astype(np.float32), "vel": vel, "acc": acc.astype(np.float32),
                "hist": hist.astype(np.float32), "rl": rl_ego.astype(np.float32), "obs": obs, "obs_mask": mask,
                "v0": np.float32(v), "laser_pose": lp, "state": np.asarray(state, dtype=np.float32)}

    def detect_obstacles(self, scan_raw: np.ndarray, lp: np.ndarray):
        """맵 벽에서 threshold 이상 떨어진 라이다 점 = 장애물 점 (라이다 기준 좌표, 최대 M개)."""
        r = np.nan_to_num(np.asarray(scan_raw, dtype=np.float64)[self.lidar.first:self.lidar.last],
                          nan=self.max_range, posinf=self.max_range, neginf=0.0)
        px, py = r * np.cos(self.fwd_angles), r * np.sin(self.fwd_angles)
        c, s = np.cos(lp[2]), np.sin(lp[2])
        world = np.stack([lp[0] + c * px - s * py, lp[1] + s * px + c * py], -1)
        with torch.no_grad():
            wd = self.map.wall_distance(torch.as_tensor(world, dtype=torch.float32)).numpy()
        sel = np.nonzero((r < 0.99 * self.max_range) & (wd > self.detect_threshold))[0]
        if sel.size > self.max_pts:
            sel = sel[np.linspace(0, sel.size - 1, self.max_pts).round().astype(int)]
        out = np.zeros((self.max_pts, 2), dtype=np.float32)
        mask = np.zeros(self.max_pts, dtype=bool)
        out[:sel.size, 0], out[:sel.size, 1] = px[sel], py[sel]
        mask[:sel.size] = True
        return out, mask


class PlannerEnv:
    """Gym 한 대 + 명령 기록 + 가속도 추정. 제어 주기 0.05 s (물리 0.01 s × 5)."""

    def __init__(self, world: World, seed: int = 0):
        self.w = world
        self.gym = F110GymEnv(world.sim_cfg, seed=seed)
        self.hist: deque = deque(maxlen=world.hist_len)
        self.prev_bv = None

    def set_obstacles(self, boxes) -> None:
        self.gym.set_obstacles(boxes)

    def reset(self, pose, v: float = 0.0, steer: float = 0.0, yaw_rate: float = 0.0) -> None:
        self.gym.reset(pose, v=v, delta=steer, yaw_rate=yaw_rate)
        self.hist.clear()
        for _ in range(self.w.hist_len):
            self.hist.append((v, steer))
        self.prev_bv = None

    def step(self, steer: float, speed: float):
        self.hist.append((speed, steer))
        _, info = self.gym.step_control(steer, speed)
        return info

    def state(self) -> np.ndarray:
        return self.gym.true_state()

    def observe(self) -> dict:
        x = self.state()
        v, beta, wz = x[3], x[6], x[5]
        bv = np.array([v * np.cos(beta), v * np.sin(beta)])
        # 차 기준 가속도 = d(v_body)/dt + ω × v_body (IMU가 재는 값과 같은 꼴), 리셋 직후는 미분항 0
        dv = np.zeros(2) if self.prev_bv is None else (bv - self.prev_bv) / self.w.dt
        acc = np.array([dv[0] - wz * bv[1], dv[1] + wz * bv[0]])
        self.prev_bv = bv
        return self.w.observe(x, self.gym.scan(), np.array(self.hist), acc)


def stack_obs(obs_list: list[dict]) -> dict:
    return {k: torch.from_numpy(np.stack([o[k] for o in obs_list])) for k in OBS_KEYS}


def model_inputs(model, b: dict):
    """관측 batch (tensor dict) → (scan, x). x는 고정 스케일로 정규화."""
    hist = b["hist"] / torch.tensor([NORM["cmd_speed"], NORM["cmd_steer"]])
    rl = b["rl"] / torch.tensor([NORM["rl_xy"], NORM["rl_xy"], NORM["rl_v"]])
    x = model.build_x(b["vel"] / NORM["vel"], b["acc"] / NORM["acc"], hist, rl)
    return b["scan"], x


def cost_ctx(b: dict) -> dict:
    """PathCost가 쓰는 ctx (런타임에 얻을 수 있는 정보만)."""
    return {"v0": b["v0"], "raceline": b["rl"], "scan": b["scan"], "obstacles": b["obs"],
            "obstacle_mask": b["obs_mask"]}
