"""Unmodified teammate MPPI core plus explicit, sensor-only TLN handover API."""
import copy
import math
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

from paths import MPPI_DIR,RACE_STACK
TEAM = MPPI_DIR
sys.path.insert(0, str(TEAM))
from planner import act, load



class MppiDriver:
    def __init__(self):
        torch.set_num_threads(2)
        self.world, self.planner, self.pp, self.config = load(TEAM/'config.yaml', TEAM/'checkpoint.pt', race_stack=str(RACE_STACK))
        self.reset()

    def reset(self):
        self.hist = deque([(0., 0.)] * self.world.hist_len, maxlen=self.world.hist_len)
        self.prev_bv = None; self.prev_time = None
        self.held = (0., 0.); self.info = None; self.latencies = []
        self.planner.gen.manual_seed(0)

    def state(self):
        return {'hist': list(self.hist), 'prev_bv': copy.deepcopy(self.prev_bv),
                'prev_time': self.prev_time, 'held': self.held,
                'generator': self.planner.gen.get_state().clone()}

    def restore(self, state):
        self.hist = deque(state['hist'], maxlen=self.world.hist_len)
        self.prev_bv = copy.deepcopy(state['prev_bv']); self.prev_time = state['prev_time']
        self.held = tuple(state['held']); self.planner.gen.set_state(state['generator'])
        self.info = None; self.latencies = []

    def propose(self, pose, bv, wz, scan, now, pose_error=(0., 0.)):
        start = time.perf_counter()
        bv = np.asarray(bv, np.float64)
        dv = np.zeros(2) if self.prev_bv is None else (bv - self.prev_bv) / max(now - self.prev_time, .001)
        acc = np.array([dv[0] - wz*bv[1], dv[1] + wz*bv[0]])
        self.prev_bv = bv.copy(); self.prev_time = now
        pose = np.array(pose, np.float64, copy=True)
        pose[:2] += pose_error[0] * np.array([-math.sin(pose[2]), math.cos(pose[2])])
        pose[2] += pose_error[1]
        obs = self.world.observe(pose, bv, scan, np.asarray(self.hist), acc)
        delta, speed, self.info = act(self.planner, self.pp, obs)
        if not np.isfinite([delta, speed]).all():
            raise RuntimeError('Nonfinite MPPI action')
        self.latencies.append((time.perf_counter() - start)*1000)
        return float(delta), float(speed)

    def commit(self, command):
        delta, speed = command
        self.held = (float(delta), float(speed)); self.hist.append((float(speed), float(delta)))

    def course_proposal(self, c, pose_error=(0., 0.)):
        o = c.obs
        bv = [o['linear_vels_x'][0], o.get('linear_vels_y', [0.])[0]]
        wz = float(o.get('ang_vels_z', [0.])[0])
        return self.propose(c.pose()[:3], bv, wz, o['scans'][0], float(c.env.unwrapped.current_time), pose_error)
