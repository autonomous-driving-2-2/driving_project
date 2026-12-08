"""Gym 시뮬레이터 설정 (sim.yaml) 읽기. 맵·race_stack 경로만 바꿔 쓸 수 있다."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import yaml

SIM_YAML = Path(__file__).resolve().parent / "sim.yaml"


class Paths(SimpleNamespace):
    @property
    def map_dir(self) -> Path:
        return Path(self.race_stack) / "stack_master" / "maps" / self.map_name

    @property
    def waypoints_path(self) -> Path:
        return self.map_dir / self.waypoints_file

    @property
    def race_manager_params_path(self) -> Path:
        return Path(self.race_stack) / self.race_manager_params

    @property
    def sim_map_stem(self) -> str:
        """F110Env 의 map 인자 (확장자 없음). <map>_orig.yaml 이 있으면 ROS 시뮬레이터처럼 그 쪽."""
        orig = self.map_dir / f"{self.map_name}_orig.yaml"
        return str(self.map_dir / (f"{self.map_name}_orig" if orig.exists() else self.map_name))


def load_sim_cfg(map_name: str | None = None, race_stack: str | None = None) -> SimpleNamespace:
    d = yaml.safe_load(open(SIM_YAML))
    paths = Paths(**d["paths"])
    if map_name:
        paths.map_name = map_name
    if race_stack:
        paths.race_stack = race_stack
    sim = SimpleNamespace(**d["sim"])
    sim.substeps = int(round(sim.control_dt / sim.physics_dt))
    return SimpleNamespace(paths=paths, sim=sim, lidar=SimpleNamespace(**d["lidar"]), vehicle=dict(d["vehicle"]))
