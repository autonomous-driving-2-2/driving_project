"""관측 만들기 (ROS 노드용).

좌표계: planner의 "차 기준" = 라이다 좌표계 (원점 = 라이다 위치 = 차 기준점에서 0.27 m 앞, x = 차 정면).
경로의 θ, 라이다 빔 각도, 레이스라인/장애물 상대좌표가 모두 이 좌표계를 쓴다.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from step_mppi_lite.lidar import LidarProcessor
from step_mppi_lite.map_geometry import MapGeometry
from step_mppi_lite.track import Raceline, to_vehicle_frame

# 모델 입력 x 정규화 스케일 (값 / scale) — 학습 때와 같아야 함
NORM = {"vel": 10.0, "acc": 10.0, "cmd_speed": 10.0, "cmd_steer": 0.4189, "rl_xy": 5.0, "rl_v": 10.0}

OBS_KEYS = ("scan", "vel", "acc", "hist", "rl", "obs", "obs_mask", "v0")


class World:
    """맵·레이스라인·라이다 처리처럼 주행 내내 바뀌지 않는 공용 객체.

    sim (config.yaml 의 sim 절): num_beams, fov, lidar_offset, control_dt, lidar(first_beam, last_beam, beams, max_range)
    track (config.yaml 의 track 절): race_stack, map_name, raceline_key
    """

    def __init__(self, sim: dict, track: dict, k_raceline: int = 16, rl_spacing: float = 0.5, rl_start: float = -0.5,
                 max_obstacle_points: int = 64, detect_threshold: float = 0.12, hist_len: int = 3):
        map_dir = Path(track["race_stack"]) / "stack_master" / "maps" / track["map_name"]
        self.raceline = Raceline(map_dir / "global_waypoints.json", track["raceline_key"])
        n_raw, fov, lc = int(sim["num_beams"]), float(sim["fov"]), sim["lidar"]
        self.num_beams = n_raw
        self.raw_angles = np.linspace(-fov/2, fov/2, n_raw)
        self.lidar = LidarProcessor(n_raw, fov, lc["first_beam"], lc["last_beam"], lc["beams"], lc["max_range"])
        # 장애물 판별용 벽 거리장: 시뮬레이터 물리/스캔과 같은 <map>_orig 맵
        self.map = MapGeometry(str(map_dir / f"{track['map_name']}_orig.yaml"), n_raw, fov)
        self.beam_angles = self.lidar.bin_angles.astype(np.float32)   # 90빔 각도 (라이다 기준)
        self.max_range = float(self.lidar.max_range)
        self.offset = float(sim["lidar_offset"])
        self.dt = float(sim["control_dt"])
        self.k, self.rl_spacing, self.rl_start = k_raceline, rl_spacing, rl_start
        self.max_pts, self.detect_threshold = max_obstacle_points, detect_threshold
        self.hist_len = hist_len
        self.fwd_angles = self.lidar.fwd_angles

    def observe(self, pose, vel_body, scan_raw: np.ndarray, hist: np.ndarray, acc: np.ndarray) -> dict:
        """차 위치·속도 + 원시 스캔 → 관측 dict (numpy).

        pose      (x, y, yaw)  맵 기준 차 기준점 (base_link)
        vel_body  (vx, vy)     차 기준 속도
        반환:
        scan      (90,)    라이다 거리 [m] (min-pool)
        vel, acc  (2,)     차 기준 속도 / 가속도
        hist      (H, 2)   최근 명령 (속도, 조향), 오래된 것부터
        rl        (k, 3)   라이다 기준 레이스라인 (x, y, v)
        obs, obs_mask      라이다 기준 장애물 점 (M, 2) / 유효 표시 (M,)
        v0                 현재 속도
        """
        x, y, yaw = pose
        lp = np.array([x + self.offset * np.cos(yaw), y + self.offset * np.sin(yaw), yaw], dtype=np.float32)
        scan = self.lidar.preprocess_scan(scan_raw) * self.max_range
        vel = np.asarray(vel_body, dtype=np.float32)

        # 레이스라인: 라이다 위치를 투영한 s0에서 rl_start부터 spacing 간격으로 k개
        rl = self.raceline
        lpt = torch.from_numpy(lp)
        s0, _ = rl.frenet(lpt[:2])
        q = rl.interpolate(s0 + self.rl_start + self.rl_spacing * torch.arange(self.k, dtype=torch.float32))
        ex, ey = to_vehicle_frame(q["x"], q["y"], lpt[0], lpt[1], lpt[2])
        rl_ego = torch.stack([ex, ey, q["v"]], -1).numpy()

        obs, mask = self.detect_obstacles(scan_raw, lp)
        return {"lidar_pose": lp, "raw_scan": np.asarray(scan_raw), "raw_angles": self.raw_angles, "scan": scan.astype(np.float32), "vel": vel, "acc": np.asarray(acc, dtype=np.float32),
                "hist": np.asarray(hist, dtype=np.float32), "rl": rl_ego.astype(np.float32), "obs": obs,
                "obs_mask": mask, "v0": np.float32(np.hypot(vel[0], vel[1]))}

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


def stack_obs(obs_list: list[dict]) -> dict:
    return {k: torch.from_numpy(np.stack([np.asarray(o[k]) for o in obs_list])) for k in OBS_KEYS}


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
