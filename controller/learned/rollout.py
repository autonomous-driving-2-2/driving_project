"""학습 컨트롤러 gym 주행: 플래너 경로를 C++ PP 대신 teacher (제어 MPPI) / student 가 추종 (ROS 타이밍 흉내 필수).

    teacher 만 주행               python3 rollout.py --latency 15 5 --act-delay 10 --pp-jitter 0.45
    teacher 주행 + 라벨 기록      ... --student none --record d.npz
    DAgger (β 확률로 teacher)     ... --student s.pt --student-beta 0.5 --record d.npz
    student 단독                  ... --student s.pt
    PPO 수집 (가우시안 탐색)      ... --student s.pt --ppo-sigma 0.05 0.03 --ppo-record p.npz   (ckpt = 체크포인트 logstd)

플래너 쪽 인자 (--config, --map, --seeds, --latency ...) 는 mppi_base_planner/evaluate.py 와 같다.
student 입력 흉내는 환경변수: STUDENT_IMU (ros), STUDENT_IMU_STD, STUDENT_NPATH, STUDENT_VX_NOISE (student.py).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mppi_base_planner"))
import evaluate as planner_eval  # noqa: E402
from sim.config import load_sim_cfg  # noqa: E402
from student import OUT_SCALE, ImuSim, load_student, make_obs, path_ego  # noqa: E402
from teacher import CtrlTeacher  # noqa: E402


def path_info(wp, x: float, y: float, v: float) -> np.ndarray:
    """PPO 보상용: 따라가는 플래너 경로 (맵 (M, ≥2)) 기준 [x, y, 속도, 경로까지 최단 거리, 가장 가까운 선분 접선 tx, ty]."""
    P = np.asarray(wp[:, :2], np.float64)
    if len(P) < 2:
        return np.array([x, y, v, np.hypot(x - P[0, 0], y - P[0, 1]), 0.0, 0.0], np.float32)
    a, b = P[:-1], P[1:]
    ab = b - a
    L2 = np.maximum((ab ** 2).sum(1), 1e-12)
    t = np.clip(((x - a[:, 0]) * ab[:, 0] + (y - a[:, 1]) * ab[:, 1]) / L2, 0.0, 1.0)
    q = a + t[:, None] * ab
    d2 = (x - q[:, 0]) ** 2 + (y - q[:, 1]) ** 2
    j = int(np.argmin(d2))
    tan = ab[j] / np.sqrt(L2[j])
    return np.array([x, y, v, np.sqrt(d2[j]), tan[0], tan[1]], np.float32)


class LearnedCtrl:
    """closed_loop.TimedStep 컨트롤러 훅.

    student_mode = False: 매 틱 teacher 명령.
    student_mode = True : student 입력을 만들고 (IMU 흉내, 명령 이력, 경로) — PPO 수집이면 student + 탐색 노이즈,
                          라벨 기록·β 가 없으면 student 단독, 아니면 teacher 라벨을 (기록하고) β 확률로 teacher 실행.
    """

    def __init__(self, teacher: CtrlTeacher, student_mode=False, net=None, beta=0.0, record=False, ppo_sigma=None):
        self.teacher, self.student_mode, self.net, self.beta = teacher, student_mode, net, beta
        self.record = [] if record else None
        self.ppo = {"sigma": ppo_sigma, "rec": []} if ppo_sigma is not None else None
        sc = load_sim_cfg().sim
        self.fov, self.lidar_offset = float(sc.fov), float(sc.lidar_offset)

    def bind(self, step, seed: int):
        self.track_length = float(step.env.w.raceline.length)
        if self.student_mode:
            self.imu = ImuSim(np.random.default_rng(seed + 777))

    def reset(self):
        self.teacher.reset()
        if self.student_mode:
            self.imu.reset()
            self.hist = [(0.0, 0.0)] * 3
            if self.ppo is not None and self.ppo["rec"]:
                self.ppo["rec"][-1][6] = 1                       # 에피소드 끝 (충돌·멈춤 후 재시작)

    def teacher_cmd(self, step):
        """특권 정보로 제어 MPPI: 참 상태, 조향 지연 버퍼, 지금 라이다 맵 좌표 점, 경로 (+ 끝 뒤 레이스라인 6 m)."""
        g = step.env.gym
        car = g.env.sim.agents[0]
        st = np.array(car.state, dtype=np.float64)
        b = list(car.steer_buffer)[:2] + [0.0] * (2 - min(len(car.steer_buffer), 2))
        sc = np.asarray(g.scan(), dtype=np.float64)
        n = len(sc)
        ang = np.linspace(-self.fov / 2, self.fov / 2, n) + st[4]
        lx, ly = st[0] + self.lidar_offset * np.cos(st[4]), st[1] + self.lidar_offset * np.sin(st[4])
        keep = (np.arange(n) % 4 == 0) & (sc < 8.0)
        pts = np.stack([lx + sc[keep] * np.cos(ang[keep]), ly + sc[keep] * np.sin(ang[keep])], -1)
        wp, rl = step.active, step.env.w.raceline
        j = int(rl.nearest_index(torch.tensor(wp[-1, :2], dtype=torch.float32)))
        stride = max(1, int(round(0.3 / rl.ds)))
        idx = [(j + stride * (i + 1)) % rl.n for i in range(int(6.0 / 0.3))]
        ext = np.zeros((len(idx), wp.shape[1]))
        ext[:, 0], ext[:, 1], ext[:, 2] = rl.x[idx].numpy(), rl.y[idx].numpy(), rl.v[idx].numpy()
        return self.teacher.act(st, b, np.concatenate([wp, ext], 0), pts, init_cmd=step.cmd)

    def tick(self, step):
        if not self.student_mode:
            return self.teacher_cmd(step)
        g = step.env.gym
        st = np.array(g.env.sim.agents[0].state, dtype=np.float64)
        imu = self.imu(st, max(step.dt_tick, 1e-3))
        n_path = getattr(self.net, "n_path", None)                 # 학습된 student 는 자기 점 수
        sc, vec = make_obs(g.scan(), imu, self.hist, path_ego(step.active, (st[0], st[1], st[4]), n_path))
        if self.ppo is not None:                                    # PPO 수집: 가우시안 탐색, 보상용 진행 s 기록
            sig = self.ppo["sigma"]
            mu = self.net.raw(sc, vec)                               # 정규화된 (조향, 속도)
            a = mu + sig * step.rng.standard_normal(2)
            logp = float(-0.5 * (((a - mu) / sig) ** 2).sum() - np.log(sig).sum() - np.log(2 * np.pi))
            cmd = (float(a[0] * OUT_SCALE[0]), float(max(a[1] * OUT_SCALE[1], 0.0)))
            s_rl, d_rl = step.env.w.raceline.frenet(torch.tensor([[st[0], st[1]]], dtype=torch.float32))
            priv = np.array([st[3], st[2], st[5], st[6], float(d_rl[0])], np.float32)
            self.ppo["rec"].append([sc, vec, priv, a.astype(np.float32), logp, float(s_rl[0]), 0,
                                    path_info(step.active, st[0], st[1], st[3])])
        elif self.record is None and self.net is not None and self.beta <= 0.0:
            cmd = self.net(sc, vec)                                  # student 단독 (teacher 안 부름)
        else:
            lab = self.teacher_cmd(step)
            if self.record is not None:
                self.record.append((sc, vec, np.array(lab, np.float32)))
            cmd = lab if self.net is None or step.rng.random() < self.beta else self.net(sc, vec)
        self.hist = self.hist[1:] + [tuple(cmd)]
        return cmd


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    planner_eval.add_args(ap)
    ap.add_argument("--teacher-opt", nargs="*", default=[], help="teacher 파라미터 key=value (예: K=1024 w_prog=20)")
    ap.add_argument("--teacher-device", default="cpu", help="teacher 롤아웃 장치 (cuda = GPU 커널)")
    ap.add_argument("--student", default=None, help="student 체크포인트, none = teacher 가 몰고 라벨만")
    ap.add_argument("--student-beta", type=float, default=0.0, help="DAgger: 틱마다 teacher 명령 실행 확률")
    ap.add_argument("--record", default=None, help="student 입력 + teacher 라벨 저장 (.npz)")
    ap.add_argument("--ppo-sigma", nargs="+", default=None, help="PPO 탐색 σ (정규화 조향, 속도) 또는 ckpt")
    ap.add_argument("--ppo-record", default=None, help="PPO 전이 저장 (.npz)")
    a = ap.parse_args()
    assert a.latency is not None, "학습 컨트롤러는 --latency 모드에서만"
    opt = {k: yaml.safe_load(v) for k, v in (kv.split("=") for kv in a.teacher_opt)}
    teacher = CtrlTeacher(load_sim_cfg().vehicle, device=a.teacher_device, dt_c=1.0 / a.pp_hz, **opt)
    net = load_student(a.student) if a.student not in (None, "none") else None
    sig = None
    if a.ppo_sigma is not None:
        assert net is not None, "--ppo-sigma 는 student 체크포인트가 필요"
        sig = (np.exp(np.asarray(torch.load(a.student, map_location="cpu", weights_only=False)["logstd"], np.float64)).reshape(-1)
               if a.ppo_sigma == ["ckpt"] else np.array([float(x) for x in a.ppo_sigma]))
    ctrl = LearnedCtrl(teacher, a.student is not None, net, a.student_beta, bool(a.record), sig)
    extra = {"teacher": a.teacher_opt}
    if a.student is not None:
        extra["student"] = {"ckpt": a.student, "beta": a.student_beta}
    planner_eval.run(a, ctrl, extra)

    if ctrl.ppo is not None and a.ppo_record:
        R = ctrl.ppo["rec"]
        if R:
            R[-1][6] = max(R[-1][6], 2)                              # 2 = 잘림 (마지막, 끝 아님)
        Path(a.ppo_record).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(a.ppo_record, scan=np.stack([r[0] for r in R]), vec=np.stack([r[1] for r in R]),
                            priv=np.stack([r[2] for r in R]), act=np.stack([r[3] for r in R]),
                            logp=np.array([r[4] for r in R], np.float32), s=np.array([r[5] for r in R], np.float32),
                            done=np.array([r[6] for r in R], np.int8), L=ctrl.track_length,
                            pinfo=np.stack([r[7] for r in R]))
    if ctrl.record is not None:
        R = ctrl.record
        Path(a.record).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(a.record, scan=np.stack([r[0] for r in R]), vec=np.stack([r[1] for r in R]),
                            y=np.stack([r[2] for r in R]))


if __name__ == "__main__":
    main()
