"""Closed-loop evaluation in F1TENTH Gym (no ROS).

Protocol (mirrors the earlier race_manager/harness campaign):
  * a new race_manager obstacle layout every lap (seeded, ``obstacles.count_eval``)
  * the car starts on the raceline just behind the start line at rest
  * collision -> event, then the car is put back on the raceline past the obstacle
    (privileged recovery, evaluation only); 5 s below 0.1 m/s -> "stuck" event and the
    same recovery; a lap slower than ``max_lap_time`` -> "timeout" event
  * lap = one full raceline length of forward progress
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from step_mppi.config import req
from step_mppi.controller import StepMPPIController
from step_mppi.env.gym_env import F110GymEnv
from step_mppi.evaluation.metrics import LapRecord, summarize
from step_mppi.track.obstacles import LayoutSampler, boxes_to_tensor, min_clearance_to_boxes


def _recovery_index(raceline, xy: np.ndarray, boxes: list, count: int, ahead_m: float) -> int:
    """First raceline index at least ``ahead_m`` ahead whose 0.8 m neighbourhood is obstacle-free."""
    rl = raceline
    i0 = int(rl.nearest_index(torch.tensor(xy, dtype=torch.float32)))
    bt, bm = boxes_to_tensor([boxes], count)
    step0 = int(ahead_m / rl.ds)
    for k in range(step0, rl.n):
        idxs = [(i0 + k + j) % rl.n for j in range(0, int(0.8 / rl.ds) + 1, 2)]
        pts = rl.xy[idxs]
        if bool((min_clearance_to_boxes(pts, bt.expand(len(idxs), -1, -1), bm.expand(len(idxs), -1)) > 0.5).all()):
            return (i0 + k) % rl.n
    return (i0 + step0) % rl.n


def evaluate(system, out_dir: Path, seed: int, laps: int | None = None, num_samples: int | None = None,
             record_trajectory: bool = True, step_callback=None) -> dict:
    """``step_callback(info: dict)`` (optional) is called after every control step, e.g. for RViz."""
    cfg = system.cfg
    laps = laps or req(cfg.eval.laps, "eval.laps")
    max_lap = float(req(cfg.eval.max_lap_time, "eval.max_lap_time"))
    count = req(cfg.obstacles.count_eval, "obstacles.count_eval")
    dt = req(cfg.sim.control_dt, "sim.control_dt")
    rl = system.raceline
    env = F110GymEnv(cfg, seed=seed)
    sampler = LayoutSampler(cfg.paths.race_stack, cfg.paths.race_manager_params, str(cfg.paths.waypoints_path),
                            count, seed)
    ctrl = StepMPPIController(system, num_samples, seed=seed)
    system.policy.eval()

    start = rl.interpolate(torch.tensor([rl.length - 1.5]))
    pose = (float(start["x"]), float(start["y"]), float(start["psi"]))
    layout = sampler.sample()
    env.set_obstacles(layout.boxes)
    env.reset(pose)
    ctrl.reset(env.true_state())

    records, latencies, traj, layouts = [], [], [], [layout.boxes]
    lap_events: list = []
    lap_t, progress, slow_t, t = 0.0, 0.0, 0.0, 0.0
    prev_s = float(rl.frenet(torch.tensor(pose[:2], dtype=torch.float32))[0])
    while len(records) < laps:
        x = env.true_state()
        t0 = time.perf_counter()
        out = ctrl.act(x, env.scan())
        latencies.append((time.perf_counter() - t0) * 1e3)
        steer, speed = (float(v) for v in out.gym_action)
        _, info = env.step_control(steer, speed)
        t += dt
        lap_t += dt
        x = env.true_state()
        s_now = float(rl.frenet(torch.tensor(x[:2], dtype=torch.float32))[0])
        ds = (s_now - prev_s + rl.length / 2) % rl.length - rl.length / 2
        progress += ds
        prev_s = s_now
        if record_trajectory:
            traj.append([t, x[0], x[1], x[3], steer, speed, len(records)])

        event = None
        if info.collided:
            event = info.collision_kind or "wall"
        slow_t = slow_t + dt if x[3] < 0.1 else 0.0
        if event is None and slow_t >= 5.0:
            event = "stuck"
        if event is not None:
            lap_events.append({"kind": event, "t": round(t, 2), "x": round(x[0], 2), "y": round(x[1], 2),
                               "s": round(s_now, 2)})
            j = _recovery_index(rl, x[:2], layout.boxes, count, 1.0 if event != "stuck" else 2.0)
            new_pose = (float(rl.x[j]), float(rl.y[j]), float(rl.psi[j]))
            old_s = s_now
            env.reset(new_pose)
            ctrl.reset(env.true_state(), (0.0, 0.0))
            prev_s = float(rl.s[j])
            progress += (prev_s - old_s + rl.length / 2) % rl.length - rl.length / 2
            slow_t = 0.0
        if lap_t > max_lap and not any(e["kind"] == "timeout" for e in lap_events):
            lap_events.append({"kind": "timeout", "t": round(t, 2), "x": round(x[0], 2), "y": round(x[1], 2),
                               "s": round(s_now, 2)})
        if step_callback is not None:
            step_callback({"t": t, "lap": len(records) + 1, "lap_t": lap_t, "state": x, "scan": env.scan(),
                           "out": out, "boxes": layout.boxes, "event": event, "records": records,
                           "obstacle_points": ctrl.last_obstacle_points, "progress": progress, "ctrl": ctrl})
        if progress >= rl.length:
            records.append(LapRecord(lap=len(records) + 1, time=round(lap_t, 3), events=lap_events))
            print(f"[eval seed {seed}] lap {len(records)} {lap_t:.2f}s events={len(lap_events)}", flush=True)
            progress -= rl.length
            lap_t, lap_events = 0.0, []
            layout = sampler.sample()
            env.set_obstacles(layout.boxes)
            layouts.append(layout.boxes)
        if lap_t > 3 * max_lap:   # hard stop for a hopeless lap
            records.append(LapRecord(lap=len(records) + 1, time=round(lap_t, 3), events=lap_events))
            progress, lap_t, lap_events = 0.0, 0.0, []
    env.set_obstacles([])
    result = summarize(records, latencies)
    result.update({"seed": seed, "num_samples": ctrl.K, "state_source": ctrl.state_source})
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"eval_seed{seed}.json", "w") as f:
        json.dump(result, f, indent=1)
    if record_trajectory:
        np.save(out_dir / f"traj_seed{seed}.npy", np.array(traj))
        with open(out_dir / f"layouts_seed{seed}.json", "w") as f:
            json.dump(layouts, f)
    return result
