"""정적 장애물: race_manager 의 배치 코드 (ROS 평가와 같은 생성기·레시피) 로 레이아웃을 뽑는다.
상자는 시뮬레이터 정보 (Gym 스캔·충돌, 학습 시작 상태 고르기) 이고 플래너는 라이다로만 본다.

상자 형식 (Gym RaceCar.static_obstacles): (x, y, theta, length, width).
"""

from __future__ import annotations

import random
import sys
from dataclasses import dataclass
from pathlib import Path

import torch
import yaml


def _import_race_manager(race_stack: str):
    pkg_root = Path(race_stack) / "utilities" / "nodes" / "race_manager"
    if str(pkg_root) not in sys.path:
        sys.path.insert(0, str(pkg_root))
    from race_manager import placement  # noqa: WPS433
    from race_manager.track import Track  # noqa: WPS433

    return placement, Track


_CACHE_DIR = Path(__file__).resolve().parents[1] / "runs" / ".cache" / "layout_candidates"


def _cached_candidates(placement, track, waypoints_file, p: dict, size: float):
    """generate_candidates 결과 (맵·설정이 같으면 항상 같음) 를 파일로 캐시 — 프로세스마다 ~2.5 s 절약.
    키 = 웨이포인트 파일 내용 + 후보 생성 파라미터 + placement.py 내용의 해시."""
    import hashlib
    import os
    import pickle
    keys = ("wall_margin", "car_width", "squeeze_clearance", "candidate_spacing", "candidate_d_step",
            "candidate_thetas", "exclusion_ahead", "exclusion_behind", "min_severity")
    h = hashlib.sha1(Path(waypoints_file).read_bytes())
    h.update(Path(placement.__file__).read_bytes())
    h.update(repr((size, [p[k] for k in keys])).encode())
    f = _CACHE_DIR / f"{h.hexdigest()}.pkl"
    if f.exists():
        try:
            with open(f, "rb") as fh:
                return pickle.load(fh)
        except Exception:
            pass
    cands = placement.generate_candidates(
        track, size=size, wall_margin=p["wall_margin"], car_width=p["car_width"],
        squeeze_clearance=p["squeeze_clearance"], spacing=p["candidate_spacing"],
        d_step=p["candidate_d_step"], thetas=list(p["candidate_thetas"]),
        exclusion_ahead=p["exclusion_ahead"], exclusion_behind=p["exclusion_behind"],
        min_severity=p["min_severity"])
    try:
        _CACHE_DIR.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(f".{os.getpid()}.tmp")
        with open(tmp, "wb") as fh:
            pickle.dump(cands, fh)
        os.replace(tmp, f)                        # 여러 프로세스가 동시에 써도 깨진 파일 없음
    except Exception:
        pass
    return cands


@dataclass
class ObstacleLayout:
    """One layout: list of boxes ``(x, y, theta, length, width)`` plus the race_manager ids."""

    boxes: list[tuple[float, float, float, float, float]]
    ids: list[str]
    recipe: str


class LayoutSampler:
    """Draws obstacle layouts exactly like race_manager's ``obstacle_spawner``.

    Args:
        race_stack: race_stack root (to import race_manager).
        params_file: ``race_manager_params.yaml``.
        waypoints_file: map ``global_waypoints.json``.
        count: obstacles per layout.
        seed: seed of the layout RNG (``random.Random`` like the spawner).
    """

    def __init__(self, race_stack: str, params_file: str, waypoints_file: str, count: int, seed: int):
        placement, Track = _import_race_manager(race_stack)
        self._placement = placement
        with open(params_file) as f:
            p = yaml.safe_load(f)["obstacle_spawner"]["ros__parameters"]
        self.p = p
        self.track = Track(str(waypoints_file))
        self.size = float(p["obstacle_size"])
        self.count = int(count)
        self.candidates = _cached_candidates(placement, self.track, waypoints_file, p, self.size)
        self.recipes = [(r, *placement.parse_recipe(r)) for r in p["recipes"]]
        self.rng = random.Random(seed)

    def sample(self) -> ObstacleLayout:
        recipe, spread, slots = self.rng.choice(self.recipes)
        chosen, _relaxed = self._placement.draw(
            self.candidates, self.count, self.rng, self.track,
            wall_margin=self.p["wall_margin"], size=self.size,
            min_obstacle_gap=self.p["min_obstacle_gap"], slots=slots,
            chicane_span=self.p["chicane_span"], car_width=self.p["car_width"],
            squeeze_clearance=self.p["squeeze_clearance"], spread=spread)
        boxes = [(c.x, c.y, c.theta, self.size, self.size) for c in chosen]
        return ObstacleLayout(boxes=boxes, ids=[c.id for c in chosen], recipe=recipe)


def boxes_to_tensor(layouts: list[list[tuple]], max_count: int, device="cpu") -> tuple[torch.Tensor, torch.Tensor]:
    """Pad a batch of box lists to ``(B, O, 5)`` plus a validity mask ``(B, O)``."""
    B = len(layouts)
    t = torch.zeros(B, max_count, 5, device=device)
    m = torch.zeros(B, max_count, dtype=torch.bool, device=device)
    for i, boxes in enumerate(layouts):
        for j, b in enumerate(boxes[:max_count]):
            t[i, j] = torch.tensor(b, dtype=torch.float32)
            m[i, j] = True
    return t, m


def point_box_signed_distance(pts: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:
    """Signed distance from points to oriented boxes (negative inside).

    Args:
        pts: (..., P, 2) world points.
        boxes: (..., O, 5) ``(x, y, theta, length, width)``.
    Returns:
        (..., P, O) signed distances, differentiable in ``pts``.
    """
    c = boxes[..., :2].unsqueeze(-3)                       # (..., 1, O, 2)
    th = boxes[..., 2].unsqueeze(-2)                        # (..., 1, O)
    half = boxes[..., 3:5].unsqueeze(-3) / 2                # (..., 1, O, 2)
    d = pts.unsqueeze(-2) - c                               # (..., P, O, 2)
    cos, sin = torch.cos(th), torch.sin(th)
    local = torch.stack([cos * d[..., 0] + sin * d[..., 1], -sin * d[..., 0] + cos * d[..., 1]], -1)
    q = local.abs() - half
    outside = torch.linalg.norm(torch.clamp(q, min=0.0) + 1e-12, dim=-1)
    inside = torch.clamp(q.max(dim=-1).values, max=0.0)
    return outside + inside


def min_clearance_to_boxes(xy: torch.Tensor, boxes: torch.Tensor, mask: torch.Tensor,
                           far: float = 100.0) -> torch.Tensor:
    """Smallest signed distance from positions ``xy`` (..., 2) to the valid boxes -> (...).

    ``boxes``/``mask`` must broadcast against ``xy``'s batch dims: (..., O, 5) / (..., O).
    """
    sd = point_box_signed_distance(xy.unsqueeze(-2), boxes).squeeze(-2)   # (..., O)
    sd = torch.where(mask, sd, torch.full_like(sd, far))
    return sd.min(dim=-1).values
