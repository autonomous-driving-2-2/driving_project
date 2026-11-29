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
from mppi_sampling import polar_to_xy, sample_and_average, prepare_noise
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
        if isinstance(noise,dict) and (noise.get('prior_mode')=='proximal' or noise.get('projection') or noise.get('cost_geometry') or noise.get('include_mean') or noise.get('reproject_group_hold')):
            raise NotImplementedError('Nominal/projection modes currently use mppi_planner/Planner; do not silently train/evaluate a different algorithm')
        # 새 샘플러 사전 준비는 양진우 담당. RNG와 기본 모드는 유지.
        if isinstance(noise, dict):
            prepare_noise(noise, cost.radii, self.device, cost.radii.dtype)
        if self.device.type != "cpu":
            self.model, self.cost = model.to(self.device), cost.to(self.device)
        self.selector = selector   # gap_select.GapSelector: 그룹별 가중평균 후 가장 좋은 그룹 (None = 전체 가중평균)
        self.var_min = None if sigma_min is None else torch.tensor(sigma_min, dtype=torch.float32) ** 2
        self.mode = mode           # "mppi": K개 가중평균, "mean": 정책 평균만
        self.gen = torch.Generator(device=self.device).manual_seed(seed)   # GPU면 GPU 난수 (CPU와 난수열은 다름)
        self.last = None

    @torch.no_grad()
    def plan(self, obs: dict):
        b = stack_obs([obs])
        dev = self.device
        scan_in, x_in = model_inputs(self.model, b)
        mean, var = self.model(scan_in.to(dev), x_in.to(dev))
        if self.var_min is not None:
            var = torch.maximum(var, self.var_min.to(dev))      # 샘플링 σ 하한 (MPPI 탐색 폭 유지)
        if self.mode == "mean":
            path, samples, w = mean, None, None
        else:
            ctx = {k: v.to(dev) for k, v in cost_ctx(b).items()}
            path, samples, costs, w = sample_and_average(mean, var, self.K, ctx, self.cost,
                                                         self.log_lam.exp(), generator=self.gen, noise=self.noise)
            if self.selector is not None:
                path = self.selector(samples, costs, ctx, self.cost, float(self.log_lam.exp()))
        self.last = {"mean": mean[0].cpu(), "samples": None if samples is None else samples[0].cpu(),
                     "weights": None if w is None else w[0].cpu()}
        path = path.cpu()
        th, v = path[0, :, 0], path[0, :, 1]
        return polar_to_xy(th, self.cost.radii.cpu()).numpy(), v.numpy()


def _reset_pp(pp, planner=None) -> None:
    """차를 순간이동시킨 뒤 PP 내부 상태(직전 조향, 가속도 기록, 웨이포인트)와 그룹 선택 기억 초기화."""
    if hasattr(pp, "reset"):
        pp.reset()
    if planner is not None and getattr(planner, "selector", None) is not None:
        planner.selector.reset()


def act(planner: Planner, pp: PurePursuit, obs: dict):
    xy, v = planner.plan(obs)
    if getattr(pp, "needs_obs", False):          # C++ PP 포팅판: 자세·가속도·레이스라인 횡오차가 필요
        steer, speed, info = pp(xy, v, obs)
    else:
        steer, speed, info = pp(xy, v, float(obs["v0"]))
    info["path_xy"], info["path_v"] = xy, v
    return steer, speed, info


def evaluate(world: World, planner: Planner, pp: PurePursuit, seed: int, laps: int = 10,
             max_lap_time: float = 60.0, count: int = 9, callback=None, verbose: bool = False) -> dict:
    rl, dt = world.raceline, world.dt
    env = PlannerEnv(world, seed=seed)
    sampler = world.layout_sampler(seed, count) if count > 0 else _NoObstacles()
    planner.gen.manual_seed(seed)
    start = rl.interpolate(torch.tensor([rl.length - 1.5]))
    pose = (float(start["x"]), float(start["y"]), float(start["psi"]))
    layout = sampler.sample()
    env.set_obstacles(layout.boxes)
    env.reset(pose)
    _reset_pp(pp, planner)

    records, latencies, lap_events, traj = [], [], [], []
    lap_t, progress, slow_t, t = 0.0, 0.0, 0.0, 0.0
    prev_s = float(rl.frenet(torch.tensor(pose[:2], dtype=torch.float32))[0])
    while len(records) < laps:
        obs = env.observe()
        t0 = time.perf_counter()
        steer, speed, info = act(planner, pp, obs)
        latencies.append((time.perf_counter() - t0) * 1e3)
        step = env.step(steer, speed)
        t += dt
        lap_t += dt
        x = env.state()
        s_now = float(rl.frenet(torch.tensor(x[:2], dtype=torch.float32))[0])
        progress += (s_now - prev_s + rl.length / 2) % rl.length - rl.length / 2
        prev_s = s_now
        traj.append([t, x[0], x[1], x[3], steer, speed, len(records)])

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
    ap.add_argument("--gap-jump", type=float, default=0.3, help="덩어리 경계: 이웃 빔 거리 차 [m]")
    ap.add_argument("--controller", default=None, choices=["python", "cpp_pp"], help="PP 종류 (기본: 학습 설정)")
    ap.add_argument("--cpp", nargs="*", default=[], help="C++ PP 포팅판 파라미터 덮어쓰기 key=value (CppPPParams)")
    ap.add_argument("--cost-w", nargs="*", default=[], help="PathCost 가중치 덮어쓰기 name=value (기존 항만)")
    ap.add_argument("--cost-p", nargs="*", default=[], help="PathCost 파라미터(속성) 덮어쓰기 name=value (기존 값만)")
    ap.add_argument("--device", default="cpu", help="model/cost 계산 장치 (cuda = GPU, GPU용 torch 필요: venvs/torch_gpu/gpy)")
    ap.add_argument("--K", type=int, default=None, help="MPPI 샘플 수 덮어쓰기")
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
                      noise=cfg["planner"].get("noise", "iid"),
                      selector=GapSelector(cost.radii, world.beam_angles, a.gap_jump, a.hold_bonus) if a.gap else None,
                      device=a.device)
    results = []
    for s in a.seeds:
        r = evaluate(world, planner, pp, s, a.laps, count=a.obstacles, verbose=True)
        tr = np.asarray(r.pop("traj"))
        r["steer_jitter"] = float(np.abs(np.diff(tr[:, 4])).mean())     # 스텝당 |Δ조향| 평균 [rad]
        results.append(r)
    sel = planner.selector
    extra = {"steer_jitter": round(float(np.mean([r["steer_jitter"] for r in results])), 4)}
    if sel is not None:
        extra |= {"group_switch": sel.n_switch, "multi_frames": sel.n_multi,
                  "switch_rate": round(sel.n_switch / max(sel.n_multi, 1), 4)}
    line = summary_line(results) | extra | {"cpp": cfg.get("cpp_pp", {}), "cost_w": a.cost_w, "cost_p": a.cost_p, "K": planner.K, "map": world.map_name, "ckpt": ck.name, "controller": cfg.get("controller", "python"), "pp": cfg["pp"], "mode": a.mode, "sigma_min": sigma_min,
            "gap": a.gap, "hold_bonus": a.hold_bonus if a.gap else None,
                                    "lam": float(log_lam.exp())}
    print(json.dumps(line))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        with open(a.out, "w") as f:
            json.dump({"summary": line, "per_seed": results}, f, indent=1)


if __name__ == "__main__":
    main()
