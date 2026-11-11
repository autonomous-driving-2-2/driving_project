"""Training instances {x0, reference, obstacles} generated with the real Gym.

Each instance: an obstacle layout (race_manager generator), an initial state near the
raceline (perturbation ranges are config, UNRESOLVED upstream), and the LiDAR scan Gym
produces at that pose with those obstacles. The scan is the only Gym output used; it
is captured once and reused for the whole rollout (user decision Q8).

Instances whose start pose already touches an obstacle or the border are rejected.

2026-10-22: each instance also stores the obstacle points detected in its scan (walls
removed with the map, see observation/obstacle_points.py), and a fraction
``train.obstacle_ahead_prob`` of the start poses is placed ``obstacle_ahead_range`` metres of
arc length before one of the layout's obstacles so most rollouts contain an avoidance.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from step_mppi.config import PROJECT_ROOT, req
from step_mppi.env.gym_env import F110GymEnv
from step_mppi.observation.builder import body_velocity
from step_mppi.track.obstacles import LayoutSampler, boxes_to_tensor, min_clearance_to_boxes
from step_mppi.types import PrivilegedInfo, TrainingBatch


class InstancePool:
    """Pre-generated instances held as tensors; :meth:`sample` draws a batch."""

    def __init__(self, data: dict):
        self.data = data
        self.size = data["x0"].shape[0]

    def batch(self, idx: torch.Tensor) -> TrainingBatch:
        d = self.data
        return TrainingBatch(x0=d["x0"][idx], lidar=d["lidar"][idx], lidar_points=d["lidar_points"][idx],
                             lidar_mask=d["lidar_mask"][idx], cmd_history0=d["cmd_history0"][idx],
                             body_vel0=d["body_vel0"][idx], s0=d["s0"][idx],
                             privileged=PrivilegedInfo(d["boxes"][idx], d["box_mask"][idx]),
                             obstacle_points=d["obstacle_points"][idx], obstacle_mask=d["obstacle_mask"][idx])

    def sample(self, batch_size: int, generator: torch.Generator | None = None) -> TrainingBatch:
        return self.batch(torch.randint(0, self.size, (batch_size,), generator=generator))

    def save(self, path: Path) -> None:
        import os
        tmp = Path(f"{path}.tmp{os.getpid()}")
        torch.save(self.data, tmp)
        tmp.replace(path)          # atomic: parallel jobs never read a half-written pool

    @classmethod
    def load(cls, path: Path) -> "InstancePool":
        return cls(torch.load(path))


def _cache_key(cfg) -> str:
    keys = {"paths": cfg.paths.__dict__, "obstacles": cfg.obstacles.__dict__, "lidar": cfg.observation.lidar.__dict__,
            "hist": cfg.observation.command_history.length, "pert": cfg.train.init_perturbation,
            "n": cfg.train.num_instances, "seed": cfg.seed, "car_radius": cfg.step_mppi.car_radius,
            "obs": cfg.observation.obstacles.__dict__, "fp": cfg.footprint.__dict__, "v": 2,
            "ahead": [cfg.train.obstacle_ahead_prob, cfg.train.obstacle_ahead_range, cfg.train.instances_per_layout]}
    return hashlib.md5(json.dumps(keys, sort_keys=True, default=str).encode()).hexdigest()[:10]


def generate_pool(system, cfg, instances_per_layout: int | None = None, verbose: bool = True) -> InstancePool:
    """Generate ``train.num_instances`` instances with Gym (CPU, NumPy)."""
    n = req(cfg.train.num_instances, "train.num_instances")
    pert = req(cfg.train.init_perturbation, "train.init_perturbation")
    seed = req(cfg.seed, "seed")
    count = req(cfg.obstacles.count_train, "obstacles.count_train")
    radius = req(cfg.step_mppi.car_radius, "step_mppi.car_radius")
    L = req(cfg.observation.command_history.length, "observation.command_history.length")
    rng = np.random.default_rng(seed)
    sampler = LayoutSampler(cfg.paths.race_stack, cfg.paths.race_manager_params, str(cfg.paths.waypoints_path),
                            count, seed)
    env = F110GymEnv(cfg, seed=seed)
    rl, lid, det, fp = system.raceline, system.lidar, system.obstacle_lidar, system.footprint
    instances_per_layout = instances_per_layout or int(cfg.train.instances_per_layout)
    p_ahead = float(cfg.train.obstacle_ahead_prob)
    ahead_lo, ahead_hi = (float(v) for v in cfg.train.obstacle_ahead_range)

    rows = {k: [] for k in ("x0", "lidar", "lidar_points", "lidar_mask", "cmd_history0", "body_vel0", "s0",
                            "obstacle_points", "obstacle_mask")}
    per_inst_boxes: list = []
    tries = 0
    while len(rows["x0"]) < n:
        layout = sampler.sample()
        env.set_obstacles(layout.boxes)
        bt, bm = boxes_to_tensor([layout.boxes], count)
        box_s = [float(rl.frenet(torch.tensor([b[0], b[1]], dtype=torch.float32))[0]) for b in layout.boxes]
        got = 0
        while got < instances_per_layout and len(rows["x0"]) < n:
            tries += 1
            if box_s and rng.uniform() < p_ahead:
                s = (box_s[rng.integers(len(box_s))] - rng.uniform(ahead_lo, ahead_hi)) % rl.length
            else:
                s = rng.uniform(0, rl.length)
            ref = rl.interpolate(torch.tensor([s]))
            d = rng.uniform(-pert["lateral_m"], pert["lateral_m"])
            px = float(ref["x"]) - d * float(torch.sin(ref["psi"]))
            py = float(ref["y"]) + d * float(torch.cos(ref["psi"]))
            yaw = float(ref["psi"]) + rng.uniform(-pert["heading_rad"], pert["heading_rad"])
            v = rng.uniform(pert["speed_min"], pert["speed_max"])
            delta = rng.uniform(-pert["steer_rad"], pert["steer_rad"])
            yr = rng.uniform(-pert["yaw_rate"], pert["yaw_rate"])
            beta = rng.uniform(-pert["slip"], pert["slip"])
            xy = torch.tensor([[px, py]], dtype=torch.float32)
            if float(min_clearance_to_boxes(xy, bt, bm)) < radius + 0.1:
                continue
            if float(rl.boundary_violation(xy, radius)) > 0:
                continue
            xs = torch.tensor([[px, py, 0.0, 0.0, yaw, 0.0, 0.0]], dtype=torch.float32)
            if float(fp.box_clearance(xs, bt, bm)) < 0.05 or float(fp.wall_clearance(xs, system.map_geom)) < 0.05:
                continue
            env.reset((px, py, yaw), v=v, delta=delta, yaw_rate=yr, beta=beta)
            raw_scan = env.scan()
            pooled = lid.preprocess_scan(raw_scan)
            pts, mask = lid.scan_world_points(pooled, np.array([px, py, yaw]))
            opts, omask = det.detect(raw_scan, np.array([px, py, yaw]))
            rows["obstacle_points"].append(torch.from_numpy(opts))
            rows["obstacle_mask"].append(torch.from_numpy(omask))
            x0 = torch.tensor([px, py, delta, v, yaw, yr, beta], dtype=torch.float32)
            rows["x0"].append(x0)
            rows["lidar"].append(torch.from_numpy(pooled))
            rows["lidar_points"].append(torch.from_numpy(pts))
            rows["lidar_mask"].append(torch.from_numpy(mask))
            rows["cmd_history0"].append(torch.tensor([[delta, v]] * L, dtype=torch.float32))
            rows["body_vel0"].append(body_velocity(x0))
            rows["s0"].append(rl.frenet(xy)[0][0])
            per_inst_boxes.append(layout.boxes)
            got += 1
            if verbose and len(rows["x0"]) % 64 == 0:
                print(f"[instances] {len(rows['x0'])}/{n} (tries {tries})", flush=True)
    data = {k: torch.stack(v) for k, v in rows.items()}
    data["boxes"], data["box_mask"] = boxes_to_tensor(per_inst_boxes, count)
    env.set_obstacles([])
    return InstancePool(data)


def load_or_generate_pool(system, cfg) -> InstancePool:
    cache_dir = PROJECT_ROOT / cfg.paths.run_dir / "instance_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"pool_{_cache_key(cfg)}.pt"
    if path.exists():
        return InstancePool.load(path)
    pool = generate_pool(system, cfg)
    pool.save(path)
    return pool
