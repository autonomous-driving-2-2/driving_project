"""2단계: 학습 컨트롤러 student. teacher (ctrl_teacher.CtrlTeacher) 를 DAgger 로 증류.

입력 (실차에서 얻을 수 있는 것만, 현재 속도 GT 없음):
  - 라이다 스캔 (1080 → 4 칸마다 270, 10 m 로 자르고 /10)                    → 1D CNN
  - IMU: yaw rate, ax, ay (차체 좌표, 시뮬에선 참 상태 미분 + 가우시안 잡음)   ┐
  - 최근 명령 3 스텝 (조향, 속도) = 6                                         ├ MLP
  - MPPI 경로 (PP 로 가는 활성 경로, 지금 차 좌표계, 앞 N 점 x, y, v)         ┘
  CNN 은닉 ⊕ MLP 은닉 → MLP → (조향, 속도)
"""

from __future__ import annotations

import os

import numpy as np
import torch
import torch.nn as nn

N_BEAM = 270
N_PATH = int(os.environ.get("STUDENT_NPATH", 31))   # 경로 점 수 (플래너 링 10 + 차 위치 = 11 점이면 충분, 예전 체크포인트는 31)
IMU_STD = (0.02, 0.3, 0.3)        # yaw rate [rad/s], ax, ay [m/s²] 잡음
OUT_SCALE = (0.4, 10.0)            # 조향 [rad], 속도 [m/s] 정규화


def path_ego(wp: np.ndarray, pose, n: int | None = None) -> np.ndarray:
    """월드 경로 (M, ≥3) → 지금 차 좌표계 (n, 3) (기본 N_PATH, 모자라면 끝 점 반복)."""
    n = N_PATH if n is None else n
    x, y, psi = pose
    c, s = np.cos(psi), np.sin(psi)
    dx, dy = wp[:, 0] - x, wp[:, 1] - y
    out = np.stack([c * dx + s * dy, -s * dx + c * dy, wp[:, 2]], -1)
    if len(out) < n:
        out = np.concatenate([out, np.repeat(out[-1:], n - len(out), 0)], 0)
    return out[:n]


class ImuSim:
    """참 상태 [x, y, δ, v, ψ, r, β] 에서 IMU (r, ax, ay) 흉내: 월드 속도 미분 → 차체 좌표 + 잡음."""

    def __init__(self, rng):
        self.rng, self.prev = rng, None
        self.reset()

    def reset(self):
        self.prev = None
        # STUDENT_VX_NOISE="scale,std": ros 모드 ay = v_측정·r 의 v 에 휠 오도메트리 오차 흉내
        #   (에피소드마다 배율 오차 U(±scale), 틱마다 가우시안 std [m/s])
        vn = os.environ.get("STUDENT_VX_NOISE")
        self.vx_scale, self.vx_std = (1.0, 0.0)
        if vn:
            sc, sd = (float(x) for x in vn.split(","))
            self.vx_scale, self.vx_std = 1.0 + self.rng.uniform(-sc, sc), sd

    def __call__(self, st, dt):
        if os.environ.get("STUDENT_IMU") == "bridge":      # gym_bridge 흉내: 차체 속도 (vx, vy) 의 단순 미분 (구심 항 없음)
            v, r, beta = st[3], st[5], st[6]
            vb = np.array([v * np.cos(beta), v * np.sin(beta)])
            a = np.zeros(2) if self.prev is None else (vb - self.prev) / dt
            self.prev = vb
            return np.array([r, a[0], a[1]]) + self.rng.normal(0, IMU_STD)
        std = np.array([float(x) for x in os.environ["STUDENT_IMU_STD"].split(",")]) if os.environ.get("STUDENT_IMU_STD") else IMU_STD
        if os.environ.get("STUDENT_IMU") == "ros":          # ROS gym_bridge + student_node imu_mode bridge 그대로: ax = d(속력)/dt, ay = 속력·r (vy = 0 이라 미끄러짐 안 보임)
            v, r = st[3], st[5]
            ax = 0.0 if self.prev is None else (v - self.prev) / dt
            self.prev = v
            v_meas = v * self.vx_scale + (self.rng.normal(0, self.vx_std) if self.vx_std > 0 else 0.0)
            return np.array([r, ax, v_meas * r]) + self.rng.normal(0, std)
        v, psi, r, beta = st[3], st[4], st[5], st[6]
        vw = np.array([v * np.cos(psi + beta), v * np.sin(psi + beta)])
        a = np.zeros(2) if self.prev is None else (vw - self.prev) / dt
        self.prev = vw
        c, s = np.cos(psi), np.sin(psi)
        ab = np.array([c * a[0] + s * a[1], -s * a[0] + c * a[1]])
        return np.array([r, ab[0], ab[1]]) + self.rng.normal(0, std)


def make_obs(scan, imu, hist, wp_ego):
    """→ (scan (N_BEAM,), vec (3 + 6 + N_PATH·3,)) float32."""
    sc = np.clip(np.asarray(scan, dtype=np.float32)[::4][:N_BEAM], 0, 10.0) / 10.0
    h = np.asarray(hist, dtype=np.float32).reshape(-1) / np.tile(np.array(OUT_SCALE, np.float32), 3)
    p = wp_ego.astype(np.float32) / np.array([5.0, 5.0, 10.0], np.float32)
    vec = np.concatenate([np.asarray(imu, np.float32) / np.array([3.0, 10.0, 10.0], np.float32), h, p.reshape(-1)])
    return sc, vec


class StudentNet(nn.Module):
    def __init__(self, n_vec=3 + 6 + N_PATH * 3, hid=128, n_out=2):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(1, 16, 7, stride=2, padding=3), nn.ReLU(),
            nn.Conv1d(16, 32, 5, stride=2, padding=2), nn.ReLU(),
            nn.Conv1d(32, 64, 5, stride=2, padding=2), nn.ReLU(),
            nn.Conv1d(64, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool1d(8), nn.Flatten(), nn.Linear(64 * 8, hid), nn.ReLU())
        self.mlp = nn.Sequential(nn.Linear(n_vec, hid), nn.ReLU(), nn.Linear(hid, hid), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(2 * hid, hid), nn.ReLU(), nn.Linear(hid, n_out))

    def forward(self, scan, vec):
        z = torch.cat([self.cnn(scan[:, None]), self.mlp(vec)], -1)
        return self.head(z)                         # 정규화된 (조향, 속도)


class StudentCtrl:
    """주행용 래퍼: obs → (조향, 속도)."""

    def __init__(self, net: StudentNet, device="cpu"):
        self.net, self.device = net.to(device).eval(), device
        self.n_path = (net.mlp[0].in_features - 9) // 3          # 체크포인트가 학습된 경로 점 수
        self.scale = torch.tensor(OUT_SCALE)

    @torch.no_grad()
    def raw(self, scan, vec) -> np.ndarray:
        """정규화된 출력 (조향/0.4, 속도/10) — PPO 탐색용."""
        return self.net(torch.as_tensor(scan)[None].to(self.device), torch.as_tensor(vec)[None].to(self.device))[0].cpu().numpy().astype(np.float64)

    @torch.no_grad()
    def __call__(self, scan, vec):
        y = self.net(torch.as_tensor(scan)[None].to(self.device), torch.as_tensor(vec)[None].to(self.device))[0].cpu()
        y = y * self.scale
        return float(y[0]), float(max(y[1], 0.0))


def load_student(path, device="cpu") -> StudentCtrl:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    net = StudentNet(**ck.get("net_kw", {}))
    net.load_state_dict(ck["model"])
    return StudentCtrl(net, device)
