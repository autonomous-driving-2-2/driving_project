#!/usr/bin/env python3
"""Evaluate a checkpoint in F1TENTH Gym (obstacle avoidance, completion, lap time).

    python3 scripts/evaluate.py --config configs/default.yaml configs/provisional_test.yaml \
        --checkpoint runs/test01/ckpt_final.pt --seeds 2026 --laps 10

Flow per control step: Gym state/scan -> policy observation -> z = pi(obs) -> K samples ->
one-step predictions -> learned costs -> softmax(-s/lambda) -> weighted [a, d_delta] ->
adapter -> Gym (steer, speed) held for 5 physics steps.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from step_mppi.config import load_config  # noqa: E402
from step_mppi.evaluation.runner import evaluate  # noqa: E402
from step_mppi.evaluation.visualize import plot_eval  # noqa: E402
from step_mppi.system import build_system  # noqa: E402
from step_mppi.training.checkpoint import load_checkpoint  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", nargs="+", default=["configs/default.yaml"])
    ap.add_argument("--checkpoint", default=None, help="omit to evaluate the untrained initialisation")
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--laps", type=int, default=None)
    ap.add_argument("--samples", type=int, default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfg = load_config(*a.config)
    system = build_system(cfg)
    if a.checkpoint:
        load_checkpoint(Path(a.checkpoint), system)
    out = Path(a.out) if a.out else (Path(a.checkpoint).parent / "eval" if a.checkpoint else Path("runs/eval_init"))
    results = {}
    for s in a.seeds or cfg.eval.seeds:
        r = evaluate(system, out, s, a.laps, a.samples)
        plot_eval(system.raceline, out, s)
        results[s] = {k: v for k, v in r.items() if k != "lap_records"}
        print(json.dumps(results[s]))
    with open(out / "summary.json", "w") as f:
        json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
