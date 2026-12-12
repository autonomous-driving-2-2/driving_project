"""F1TENTH Gym (race_stack 포크) 를 ROS 없이 직접 씀: 정적 장애물 넣기, 제어 주기 한 번 (= 물리 substeps 번 같은 명령),
참 상태와 센서 출력 (스캔) 을 따로 꺼냄."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class StepInfo:
    """Outcome of one control step."""

    collided: bool
    collision_kind: str | None   # 'obstacle' | 'wall' | None (Gym fork's iTTC classification)
    physics_steps: int


class F110GymEnv:
    def __init__(self, cfg, seed: int = 0):
        from f110_gym.envs.base_classes import Integrator, RaceCar
        from f110_gym.envs.f110_env import F110Env

        integ = {"RK4": Integrator.RK4, "Euler": Integrator.Euler}[cfg.sim.integrator]
        self._RaceCar = RaceCar
        self.env = F110Env(map=cfg.paths.sim_map_stem, map_ext=".png", num_agents=1,
                           timestep=cfg.sim.physics_dt, integrator=integ, params=dict(cfg.vehicle), seed=seed)
        self.substeps = cfg.sim.substeps
        self.last_obs: dict | None = None

    # ---------------------------------------------------------------- obstacles
    def set_obstacles(self, boxes: list[tuple[float, float, float, float, float]]) -> None:
        """Gym fork stores static obstacles in a class variable shared by all agents."""
        self._RaceCar.static_obstacles = list(boxes)

    # -------------------------------------------------------------------- reset
    def reset(self, pose: tuple[float, float, float], v: float = 0.0, delta: float = 0.0,
              yaw_rate: float = 0.0, beta: float = 0.0) -> dict:
        """Reset to ``pose`` = (x, y, yaw) and overwrite the dynamic state.

        Gym's reset performs one zero-command physics step; the state fields are written
        afterwards and the scan returned is the one of the reset pose.
        """
        obs, _, _, _ = self.env.reset(np.array([list(pose)], dtype=np.float64))
        agent = self.env.sim.agents[0]
        agent.state[0], agent.state[1], agent.state[4] = pose[0], pose[1], pose[2]
        agent.state[2], agent.state[3], agent.state[5], agent.state[6] = delta, v, yaw_rate, beta
        self.last_obs = obs
        return obs

    # --------------------------------------------------------------------- step
    def step_control(self, steer_cmd: float, speed_cmd: float) -> tuple[dict, StepInfo]:
        """Hold ``[steer_cmd, speed_cmd]`` for one control period; stop early on collision."""
        action = np.array([[steer_cmd, speed_cmd]], dtype=np.float64)
        obs = self.last_obs
        n = 0
        for n in range(1, self.substeps + 1):
            obs, _, _, _ = self.env.step(action)
            if obs["collisions"][0]:
                break
        self.last_obs = obs
        agent = self.env.sim.agents[0]
        collided = bool(obs["collisions"][0])
        return obs, StepInfo(collided=collided, collision_kind=agent.collision_kind if collided else None,
                             physics_steps=n)

    # ------------------------------------------------------------ ground truth
    def true_state(self) -> np.ndarray:
        """[x, y, delta, v, yaw, yaw_rate, beta] — privileged simulator state."""
        return np.array(self.env.sim.agents[0].state, dtype=np.float64).copy()

    def scan(self) -> np.ndarray:
        return np.asarray(self.last_obs["scans"][0], dtype=np.float64)
