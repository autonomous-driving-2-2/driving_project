"""Evaluation metrics: obstacle avoidance, completion, lap time.

Same rules as the earlier ROS tuning campaign (so numbers are comparable): a lap is
*clean* when it has no collision (obstacle or wall), no 5 s standstill and finishes
within ``max_lap_time``; success rate = clean laps / laps.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np


@dataclass
class LapRecord:
    lap: int
    time: float
    events: list = field(default_factory=list)    # dicts {kind, t, x, y, s}

    @property
    def clean(self) -> bool:
        return not self.events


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
