#!/usr/bin/env python3
"""Train Step-MPPI.

    python3 scripts/train.py --config configs/default.yaml configs/provisional_test.yaml --run test01

Flow: load config -> build system -> instance pool (Gym, cached) -> Trainer.train()
(per iteration: sample M instances -> H-step Step-MPPI rollout -> long-horizon
objective -> backward once -> Adam on theta, phi, lambda) -> checkpoints + CSV log.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from step_mppi.config import load_config, req  # noqa: E402
from step_mppi.evaluation.runner import evaluate  # noqa: E402
from step_mppi.evaluation.visualize import plot_training  # noqa: E402
from step_mppi.system import build_system  # noqa: E402
from step_mppi.training.checkpoint import load_checkpoint  # noqa: E402
from step_mppi.training.instances import load_or_generate_pool  # noqa: E402
from step_mppi.training.trainer import Trainer  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", nargs="+", default=["configs/default.yaml"])
    ap.add_argument("--run", required=True)
    ap.add_argument("--iterations", type=int, default=0, help="override train.iterations")
    ap.add_argument("--resume", default=None, help="checkpoint to continue from")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--detect-anomaly", action="store_true", help="debug NaNs (slow)")
    a = ap.parse_args()
    cfg = load_config(*a.config)
    open_items = cfg.unresolved()
    if open_items:
        print("UNRESOLVED config values (decide with the user or add an overlay):\n  " + "\n  ".join(open_items))
        sys.exit(2)
    if a.detect_anomaly:
        torch.autograd.set_detect_anomaly(True)
    if a.threads:
        torch.set_num_threads(a.threads)
    torch.manual_seed(req(cfg.seed, "seed"))
    system = build_system(cfg)
    pool = load_or_generate_pool(system, cfg)
    print(f"instance pool: {pool.size}")

    def eval_fn(sys_, out_dir):
        for s in cfg.eval.seeds:
            r = evaluate(sys_, out_dir, s)
            print(f"[eval] seed {s}: success {r['success_rate']} mean lap {r['mean_clean_lap_s']}")
        sys_.policy.train()

    if a.iterations:
        cfg.train.iterations = a.iterations
    trainer = Trainer(system, pool, a.run, evaluate_fn=eval_fn)
    if a.resume:
        load_checkpoint(Path(a.resume), system, trainer.optimizer)
    run_dir = trainer.train()
    print("plot:", plot_training(run_dir / "train_log.csv"))


if __name__ == "__main__":
    main()
