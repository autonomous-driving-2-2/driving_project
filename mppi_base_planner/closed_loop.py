"""Gym 폐루프: 플래너 → C++ PP (gym 포트) → Gym. 평가 (evaluate), 학습 풀 갱신용 상태 수집 (collect).

두 가지 타이밍:
  동기식 (timing=None)  0.05 s 마다 계획 → 그 경로로 PP 한 번 → 같은 명령으로 물리 5 스텝.
  ROS 흉내 (TimedStep)  계획 20 Hz + 경로 지연 (가우시안), PP 40 Hz 비동기, 명령 적용 지연·틱 흔들림.
                        컨트롤러 훅 (controller/learned 의 teacher·student) 을 PP 대신 끼울 수 있다.

평가 규칙: 랩마다 race_manager 장애물 새로 배치, 충돌·5 초 정지면 장애물 뒤 레이스라인으로 옮겨 계속,
충돌·정지·시간초과 없는 랩 = clean. 성공률 = clean 랩 / 랩.
"""

from __future__ import annotations

import sys
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from planner import Planner, path_to_waypoints
from sim.gym_env import F110GymEnv, StepInfo
from sim.obstacles import boxes_to_tensor, min_clearance_to_boxes
from world import World

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "controller" / "cpp_pp"))
from pp_port import CppPPParams, CppPurePursuit  # noqa: E402


# make_pp 함수는 김민호 담당
def make_pp(cfg: dict, world: World) -> CppPurePursuit:
    """설정 cpp_pp 값으로 C++ PP 포트 (맵마다 레이스라인이 달라 맵마다 하나)."""
    return CppPurePursuit(world.raceline, CppPPParams(**cfg.get("cpp_pp", {})))


# PlannerEnv 클래스는 김민호 담당
class PlannerEnv:
    """Gym 한 대 + 최근 명령 기록 + 차 기준 가속도 추정. 제어 주기 0.05 s (물리 0.01 s × 5)."""

    # __init__ 함수는 김민호 담당
    def __init__(self, world: World, seed: int = 0):
        self.w = world
        self.gym = F110GymEnv(world.sim_cfg, seed=seed)
        self.hist: deque = deque(maxlen=world.hist_len)
        self.prev_bv = None

    # set_obstacles 함수는 김민호 담당
    def set_obstacles(self, boxes) -> None:
        self.gym.set_obstacles(boxes)

    # reset 함수는 김민호 담당
    def reset(self, pose, v: float = 0.0, steer: float = 0.0, yaw_rate: float = 0.0) -> None:
        self.gym.reset(pose, v=v, delta=steer, yaw_rate=yaw_rate)
        self.hist.clear()
        self.hist.extend([(v, steer)] * self.w.hist_len)
        self.prev_bv = None

    # step 함수는 김민호 담당
    def step(self, steer: float, speed: float) -> StepInfo:
        self.hist.append((speed, steer))
        return self.gym.step_control(steer, speed)[1]

    # state 함수는 김민호 담당
    def state(self) -> np.ndarray:
        """[x, y, δ, v, ψ, r, β] (gym 참 상태)."""
        return self.gym.true_state()

    # observe 함수는 김민호 담당
    def observe(self) -> dict:
        x = self.state()
        v, wz, beta = x[3], x[5], x[6]
        bv = np.array([v * np.cos(beta), v * np.sin(beta)])
        # 차 기준 가속도 = d(v_body)/dt + ω × v_body (IMU 가 재는 꼴), 리셋 직후는 미분항 0
        dv = np.zeros(2) if self.prev_bv is None else (bv - self.prev_bv) / self.w.dt
        acc = np.array([dv[0] - wz * bv[1], dv[1] + wz * bv[0]])
        self.prev_bv = bv
        return self.w.observe((x[0], x[1], x[4]), bv.astype(np.float32), self.gym.scan(), np.array(self.hist), acc,
                              v0=float(v), state=x)


# _reset_all 함수는 김민호 담당
def _reset_all(pp, planner) -> None:
    """차를 옮긴 뒤 PP 내부 상태 (직전 조향, 가속도 기록, 웨이포인트) 와 묶음 선택 기억 초기화."""
    pp.reset()
    planner.reset()


# act 함수는 김민호 담당
def act(planner: Planner, pp: CppPurePursuit, obs: dict, offset: float):
    """동기식 한 스텝: 계획 → 웨이포인트 (못 만들면 직전 것) → PP."""
    xy, v = planner.plan(obs)
    st = obs["state"]
    try:
        wp = path_to_waypoints(xy, v, (float(st[0]), float(st[1]), float(st[4])), offset)
    except ValueError:
        wp = None
    vel_acc = {"state": st, "vel": obs["vel"], "acc": obs["acc"]}
    steer, speed = pp(vel_acc, wp)
    return steer, speed, xy, v


# TimedStep 클래스는 김민호 담당
class TimedStep:
    """ROS 타이밍 흉내. timing: mean, std (경로 지연 ms), pp_period (ms), jitter (틱 간격 log-정규 σ), act_delay (ms).

    플래너 경로는 계획 시점 자세로 맵 좌표 웨이포인트로 바꿔 두고, 지연 뒤 활성 경로를 교체한다.
    PP (또는 ctrl 훅) 는 pp_period 마다 지금 상태로 활성 경로를 추종, 물리 10 ms 마다 마지막 명령 적용.
    ctrl 훅: bind(step, seed), reset(), tick(step) → (조향, 속도). 활성 경로가 생긴 뒤에만 부른다.
    """

    # __init__ 함수는 김민호 담당
    def __init__(self, env: PlannerEnv, pp: CppPurePursuit, timing: dict, seed: int, ctrl=None):
        self.env, self.pp, self.T, self.ctrl = env, pp, timing, ctrl
        self.phys_ms = 1e3 * env.w.sim_cfg.sim.physics_dt
        self.rng = np.random.default_rng(seed + 12345)
        if ctrl is not None:
            ctrl.bind(self, seed)
        self.reset()

    # reset 함수는 김민호 담당
    def reset(self):
        self.active, self.cmd, self.t, self.next_pp, self.prev_v = None, (0.0, 0.0), 0.0, 0.0, None
        self.last_tick, self.dt_tick, self.pend, self.applied = None, None, [], None
        if self.ctrl is not None:
            self.ctrl.reset()

    # _pp_obs 함수는 김민호 담당
    def _pp_obs(self):
        x = self.env.state()
        v = float(x[3]) * np.cos(float(x[6]))
        a = 0.0 if self.prev_v is None else (v - self.prev_v) / (self.T["pp_period"] / 1e3)
        self.prev_v = v
        return {"state": x, "vel": np.array([v, 0.0]), "acc": np.array([a, 0.0])}

    # _tick 함수는 김민호 담당
    def _tick(self, tk: float):
        T = self.T
        last = tk - T["pp_period"] if self.last_tick is None else self.last_tick
        self.dt_tick, self.last_tick = (tk - last) / 1e3, tk
        if self.ctrl is not None and self.active is not None:
            self.cmd = self.ctrl.tick(self)
        else:
            self.cmd = self.pp(self._pp_obs(), self.active)
        if T["act_delay"] > 0:              # ROS 처럼 명령이 늦게 적용 (/drive → 다음 브리지 스텝 + 스캔 나이)
            self.pend.append((tk + T["act_delay"] + 10.0 * self.rng.random(), self.cmd))
        jit = T["jitter"]                   # ROS 시뮬처럼 제어 틱 간격 (물리 시간) 흔들림
        self.next_pp += T["pp_period"] * (float(np.clip(np.exp(self.rng.normal(-0.5 * jit * jit, jit)), 0.4, 2.4))
                                          if jit > 0 else 1.0)

    # step 함수는 김민호 담당
    def step(self, xy, v, obs) -> StepInfo:
        st = obs["state"]
        try:
            new_wp = path_to_waypoints(xy, v, (float(st[0]), float(st[1]), float(st[4])), self.env.w.offset)
        except ValueError:
            new_wp = None
        d = float(np.clip(self.rng.normal(self.T["mean"], self.T["std"]), 0.0, 45.0))
        if self.active is None:
            self.active, d = new_wp, 0.0
        g = self.env.gym
        o, n = g.last_obs, 0
        for k in range(g.substeps):
            tk = self.t + self.phys_ms * k
            if new_wp is not None and self.phys_ms * k >= d:
                self.active, new_wp = new_wp, None
            if tk >= self.next_pp:
                self._tick(tk)
            if self.T["act_delay"] > 0:
                while self.pend and self.pend[0][0] <= tk:
                    self.applied = self.pend.pop(0)[1]
                self.cmd = self.applied or (0.0, 0.0)
            o, _, _, _ = g.env.step(np.array([[self.cmd[0], self.cmd[1]]], dtype=np.float64))
            n = k + 1
            if o["collisions"][0]:
                break
        g.last_obs = o
        self.t += self.phys_ms * g.substeps
        self.env.hist.append((self.cmd[1], self.cmd[0]))
        collided = bool(o["collisions"][0])
        return StepInfo(collided, g.env.sim.agents[0].collision_kind if collided else None, n)


# ------------------------------------------------------------------------------ 랩 기록
# LapRecord 클래스는 김민호 담당
@dataclass
class LapRecord:
    lap: int
    time: float
    events: list = field(default_factory=list)    # {kind, t, x, y, s}

    # clean 함수는 김민호 담당
    @property
    def clean(self) -> bool:
        return not self.events


# summarize 함수는 김민호 담당
def summarize(laps: list[LapRecord], latencies_ms: list[float]) -> dict:
    clean = [l.time for l in laps if l.clean]
    ev = [e for l in laps for e in l.events]
    return {
        "laps": len(laps),
        "success_rate": round(len(clean) / max(len(laps), 1), 3),
        "mean_clean_lap_s": round(float(np.mean(clean)), 3) if clean else None,
        "best_clean_lap_s": round(min(clean), 3) if clean else None,
        "collisions_obstacle": sum(e["kind"] == "obstacle" for e in ev),
        "collisions_wall": sum(e["kind"] == "wall" for e in ev),
        "stuck": sum(e["kind"] == "stuck" for e in ev),
        "timeouts": sum(e["kind"] == "timeout" for e in ev),
        "latency_ms_mean": round(float(np.mean(latencies_ms)), 2) if latencies_ms else None,
        "latency_ms_p95": round(float(np.percentile(latencies_ms, 95)), 2) if latencies_ms else None,
        "lap_records": [asdict(l) | {"clean": l.clean} for l in laps],
    }


# summary_line 함수는 김민호 담당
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


# recovery_index 함수는 김민호 담당
def recovery_index(rl, xy, boxes: list, count: int, ahead_m: float) -> int:
    """ahead_m 앞부터, 0.8 m 구간에 장애물이 없는 첫 레이스라인 인덱스."""
    i0 = int(rl.nearest_index(torch.tensor(xy, dtype=torch.float32)))
    step0 = int(ahead_m / rl.ds)
    if count <= 0:
        return (i0 + step0) % rl.n
    bt, bm = boxes_to_tensor([boxes], count)
    for k in range(step0, rl.n):
        idxs = [(i0 + k + j) % rl.n for j in range(0, int(0.8 / rl.ds) + 1, 2)]
        pts = rl.xy[idxs]
        if bool((min_clearance_to_boxes(pts, bt.expand(len(idxs), -1, -1), bm.expand(len(idxs), -1)) > 0.5).all()):
            return (i0 + k) % rl.n
    return (i0 + step0) % rl.n


# _NoObstacles 클래스는 김민호 담당
class _NoObstacles:
    # _Layout 클래스는 김민호 담당
    class _Layout:
        boxes: list = []

    # sample 함수는 김민호 담당
    def sample(self):
        return self._Layout()


# ---------------------------------------------------------------------------------- 평가
# evaluate 함수는 김민호 담당 (start_pose 첫 랩 처리는 최영진 #14)
def evaluate(world: World, planner: Planner, pp: CppPurePursuit, seed: int, laps: int = 10, count: int = 9,
             timing: dict | None = None, ctrl=None, max_lap_time: float = 60.0, start_back: float = 1.5,
             mu_scale: float = 1.0, mu_rand=None, start_pose=None, verbose: bool = False) -> dict:
    """seed 하나로 laps 랩. count = 랩마다 장애물 수, timing = ROS 타이밍 흉내 (None = 동기식),
    ctrl = TimedStep 컨트롤러 훅, start_back = 출발·랩 경계가 출발선 몇 m 뒤, mu_* = gym 노면 마찰 배율,
    start_pose = 첫 출발 자세 (x, y, ψ) (ROS sim 처럼 맵 원점 정지 출발; None = 출발선 start_back m 뒤)."""
    rl, dt = world.raceline, world.dt
    env = PlannerEnv(world, seed=seed)
    mu = mu_scale * (float(np.random.default_rng(seed + 4242).uniform(*mu_rand)) if mu_rand is not None else 1.0)
    if mu != 1.0:                                    # 강건성 시험: gym 차만 (teacher 모델은 그대로)
        for ag in env.gym.env.sim.agents:
            ag.params = dict(ag.params, mu=ag.params["mu"] * mu)
    sampler = world.layout_sampler(seed, count) if count > 0 else _NoObstacles()
    planner.gen.manual_seed(seed)
    start = rl.interpolate(torch.tensor([rl.length - start_back]))
    pose = (float(start["x"]), float(start["y"]), float(start["psi"]))
    if start_pose is not None:
        pose = tuple(float(v) for v in start_pose)
    layout = sampler.sample()
    env.set_obstacles(layout.boxes)
    env.reset(pose)
    _reset_all(pp, planner)
    timed = TimedStep(env, pp, timing, seed, ctrl) if timing else None

    records, latencies, lap_events, traj = [], [], [], []
    lap_t, progress, slow_t, t = 0.0, 0.0, 0.0, 0.0
    prev_s = float(rl.frenet(torch.tensor(pose[:2], dtype=torch.float32))[0])
    if start_pose is not None:     # ROS 처럼 장애물은 출발선 (s = 0) 을 지날 때만 다시 놓임 → 첫 랩 = 출발선까지 + 한 바퀴
        progress = prev_s - rl.length
    while len(records) < laps:
        obs = env.observe()
        t0 = time.perf_counter()
        if timed is None:
            steer, speed, _, _ = act(planner, pp, obs, world.offset)
            latencies.append((time.perf_counter() - t0) * 1e3)
            step = env.step(steer, speed)
        else:
            xy, v = planner.plan(obs)
            latencies.append((time.perf_counter() - t0) * 1e3)
            step = timed.step(xy, v, obs)
            steer, speed = timed.cmd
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
        if event is not None:
            lap_events.append({"kind": event, "t": round(t, 2), "x": round(x[0], 2), "y": round(x[1], 2),
                               "s": round(s_now, 2)})
            j = recovery_index(rl, x[:2], layout.boxes, count, 2.0 if event == "stuck" else 1.0)
            env.reset((float(rl.x[j]), float(rl.y[j]), float(rl.psi[j])))
            _reset_all(pp, planner)
            if timed is not None:
                timed.reset()
            new_s = float(rl.s[j])
            progress += (new_s - s_now + rl.length / 2) % rl.length - rl.length / 2
            prev_s, slow_t = new_s, 0.0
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


# collect 함수는 김민호 담당
def collect(world: World, planner: Planner, pp: CppPurePursuit, n: int, seed: int, stride: int = 4,
            episode_steps: int = 300, count: int = 9, speed_range=(0.0, 6.0)):
    """지금 플래너로 Gym 을 몰며 stride 스텝마다 관측 저장 (학습 풀 갱신). 충돌·episode_steps 면
    무작위 레이스라인 위치에서 재시작 (충돌 직전 상태 = 정책이 틀리는 상태가 풀에 들어감)."""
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
        _reset_all(pp, planner)
        return layout

    layout, t = start(), 0
    while len(rows) < n:
        obs = env.observe()
        if t % stride == 0:
            rows.append(obs)
            boxes.append(layout.boxes)
        steer, speed, _, _ = act(planner, pp, obs, world.offset)
        info = env.step(steer, speed)
        t += 1
        if info.collided or t >= episode_steps:
            layout, t = start(), 0
    env.set_obstacles([])
    return rows, boxes
