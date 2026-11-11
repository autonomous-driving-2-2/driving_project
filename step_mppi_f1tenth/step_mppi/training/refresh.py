"""[EXTENSION 2026-10-22] On-policy instance refresh (DAgger-style state distribution).

Every ``train.refresh_every`` iterations the current controller drives Gym (no gradient)
on fresh race_manager layouts; every ``refresh_stride`` control steps the visited state is
stored as a training instance exactly like :func:`generate_pool` does (scan, detected
obstacle points, command history, IMU velocity), and ``refresh_fraction`` of the pool is
overwritten with them. Collisions restart the episode at a random raceline pose, so the
states just before a collision -- the ones the policy gets wrong -- enter the pool.
"""

from __future__ import annotations

import numpy as np
import torch

from step_mppi.controller import StepMPPIController
from step_mppi.env.gym_env import F110GymEnv
from step_mppi.observation.builder import body_velocity
from step_mppi.track.obstacles import LayoutSampler, boxes_to_tensor


class OnPolicyRefresher:
    def __init__(self, system, cfg, seed: int):
        tc = cfg.train
        self.system, self.cfg = system, cfg
        self.every = int(tc.refresh_every)
        self.fraction = float(tc.refresh_fraction)
        self.stride = int(tc.refresh_stride)
        self.episode_steps = int(tc.refresh_episode_steps)
        self.count = int(cfg.obstacles.count_train)
        self.env = F110GymEnv(cfg, seed=seed)
        self.sampler = LayoutSampler(cfg.paths.race_stack, cfg.paths.race_manager_params,
                                     str(cfg.paths.waypoints_path), self.count, seed + 1)
        self.rng = np.random.default_rng(seed + 2)
        self.ctrl = StepMPPIController(system, int(tc.refresh_samples), seed=seed + 3)

    def _start(self):
        rl = self.system.raceline
        layout = self.sampler.sample()
        self.env.set_obstacles(layout.boxes)
        i = int(self.rng.integers(rl.n))
        v = float(self.rng.uniform(0.0, 6.0))
        self.env.reset((float(rl.x[i]), float(rl.y[i]), float(rl.psi[i])), v=v)
        self.ctrl.reset(self.env.true_state(), (0.0, v))
        return layout

    @torch.no_grad()
    def collect(self, n: int) -> dict:
        s, rl = self.system, self.system.raceline
        rows = {k: [] for k in ("x0", "lidar", "lidar_points", "lidar_mask", "cmd_history0", "body_vel0", "s0",
                                "obstacle_points", "obstacle_mask")}
        boxes = []
        layout, t = self._start(), 0
        while len(rows["x0"]) < n:
            x = self.env.true_state()
            scan = self.env.scan()
            if t % self.stride == 0:
                pose = x[[0, 1, 4]]
                pooled = s.lidar.preprocess_scan(scan)
                pts, mask = s.lidar.scan_world_points(pooled, pose)
                opts, omask = s.obstacle_lidar.detect(scan, pose)
                xt = torch.tensor(x, dtype=torch.float32)
                rows["x0"].append(xt)
                rows["lidar"].append(torch.from_numpy(pooled))
                rows["lidar_points"].append(torch.from_numpy(pts))
                rows["lidar_mask"].append(torch.from_numpy(mask))
                rows["cmd_history0"].append(self.ctrl.hist[0].clone())
                rows["body_vel0"].append(self.ctrl.prev_bv[0].clone())
                rows["s0"].append(rl.frenet(xt[:2])[0])
                rows["obstacle_points"].append(torch.from_numpy(opts))
                rows["obstacle_mask"].append(torch.from_numpy(omask))
                boxes.append(layout.boxes)
            out = self.ctrl.act(x, scan)
            _, info = self.env.step_control(float(out.gym_action[0]), float(out.gym_action[1]))
            t += 1
            if info.collided or t >= self.episode_steps:
                layout, t = self._start(), 0
        data = {k: torch.stack(v) for k, v in rows.items()}
        data["boxes"], data["box_mask"] = boxes_to_tensor(boxes, self.count)
        return data

    def refresh(self, pool) -> int:
        n = max(1, int(self.fraction * pool.size))
        new = self.collect(n)
        idx = torch.from_numpy(self.rng.choice(pool.size, n, replace=False))
        for k, v in new.items():
            pool.data[k][idx] = v.to(pool.data[k].dtype)
        self.system.policy.train()
        return n
