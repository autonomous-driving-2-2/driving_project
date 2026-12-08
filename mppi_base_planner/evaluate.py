"""Gym 평가: 플래너 + C++ PP 포트로 랩 주행, 성공률·랩타임.

    python3 evaluate.py                                   # configs/drive.yaml + checkpoint.pt, hyhall12
    python3 evaluate.py --map berlin --seeds 2026 7 --laps 10 --latency 15 5 --act-delay 15 --pp-jitter 0.45
    python3 evaluate.py --config runs/t227/config.yaml --ckpt runs/t227/ckpt_007000.pt --set planner.K_eval=256

설정 덮어쓰기는 --set a.b=값 (예: cost.weights.collision=20, planner.gap=null, cpp_pp.m_l1=0.35).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from closed_loop import evaluate, make_pp, summary_line
from planner import ROOT, load_planner


def add_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--config", nargs="+", default=[str(ROOT / "configs/drive.yaml")], help="설정 yaml (차례로 덮어씀)")
    ap.add_argument("--ckpt", default=str(ROOT / "checkpoint.pt"))
    ap.add_argument("--set", nargs="*", default=[], help="설정 덮어쓰기 a.b=값")
    ap.add_argument("--map", default=None, help="맵 (기본: 설정 track.map_name)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[2026, 7])
    ap.add_argument("--laps", type=int, default=10)
    ap.add_argument("--obstacles", type=int, default=9, help="랩마다 장애물 수 (0 = 없음)")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--device", default="cpu", help="모델·cost 계산 장치")
    ap.add_argument("--latency", type=float, nargs=2, default=None, metavar=("MEAN_MS", "STD_MS"),
                    help="ROS 타이밍 흉내: 경로 지연 가우시안 + PP 비동기 (기본: 동기식)")
    ap.add_argument("--pp-hz", type=float, default=40.0, help="--latency: PP 주기 [Hz] (C++ controller_manager 40 Hz)")
    ap.add_argument("--pp-jitter", type=float, default=0.0, help="--latency: 제어 틱 간격 log-정규 σ (예 0.45)")
    ap.add_argument("--act-delay", type=float, default=0.0, help="--latency: 명령 적용 지연 [ms] + U(0, 10)")
    ap.add_argument("--mu-scale", type=float, default=1.0, help="gym 노면 마찰 배율")
    ap.add_argument("--mu-rand", type=float, nargs=2, default=None, help="시드마다 마찰 배율 U(lo, hi) 추가")
    ap.add_argument("--start-back", type=float, default=1.5,
                    help="출발·랩 경계가 출발선 몇 m 뒤 (0.5 = race_manager 제외 구역 안, 차 앞에 장애물 안 생김)")
    ap.add_argument("--save-traj", default=None, help="시드별 궤적 .npz (t x y v steer speed lap r beta)")
    ap.add_argument("--out", default=None, help="결과 json")


def run(a, ctrl=None, extra: dict | None = None) -> dict:
    """add_args 의 인자로 시드마다 evaluate → 요약 출력·저장. ctrl: TimedStep 컨트롤러 훅 (--latency 필요)."""
    torch.set_num_threads(a.threads)
    world, planner, cfg = load_planner(a.config, a.ckpt, a.map, a.set, a.device)
    pp = make_pp(cfg, world)
    timing = None
    if a.latency is not None:
        timing = {"mean": a.latency[0], "std": a.latency[1], "pp_period": 1e3 / a.pp_hz, "jitter": a.pp_jitter,
                  "act_delay": a.act_delay}
    assert ctrl is None or timing is not None, "컨트롤러 훅은 --latency 모드에서만"
    results, trajs = [], {}
    for s in a.seeds:
        r = evaluate(world, planner, pp, s, a.laps, count=a.obstacles, timing=timing, ctrl=ctrl,
                     start_back=a.start_back, mu_scale=a.mu_scale, mu_rand=a.mu_rand, verbose=True)
        tr = np.asarray(r.pop("traj"))
        trajs[str(s)] = tr
        r["steer_jitter"] = float(np.abs(np.diff(tr[:, 4])).mean())     # 스텝당 |Δ조향| 평균 [rad]
        results.append(r)
    line = summary_line(results) | {"steer_jitter": round(float(np.mean([r["steer_jitter"] for r in results])), 4),
                                    "map": world.map_name, "ckpt": Path(a.ckpt).name, "set": a.set}
    if timing:
        line["timing"] = timing
    if planner.selector is not None:
        sel = planner.selector
        line |= {"group_switch": sel.n_switch, "multi_frames": sel.n_multi,
                 "switch_rate": round(sel.n_switch / max(sel.n_multi, 1), 4)}
    line |= extra or {}
    print(json.dumps(line))
    if a.save_traj:
        Path(a.save_traj).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(a.save_traj, **trajs)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        with open(a.out, "w") as f:
            json.dump({"summary": line, "per_seed": results}, f, indent=1)
    return line


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_args(ap)
    run(ap.parse_args())


if __name__ == "__main__":
    main()
