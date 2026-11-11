"""Joint optimisation of theta (policy), phi (cost weights) and lambda (temperature).   [PAPER]

One iteration = sample M instances -> unrolled H-step Step-MPPI rollout -> long-horizon
objective -> one backward pass -> gradient clip -> Adam step. Separate learning rates per
parameter group (values are config, UNRESOLVED upstream).
"""

from __future__ import annotations

import contextlib
import csv
import time
from pathlib import Path

import torch

from step_mppi.config import PROJECT_ROOT, req, save_config
from step_mppi.training.checkpoint import save_checkpoint
from step_mppi.training.instances import InstancePool
from step_mppi.training.objective import LongHorizonObjective
from step_mppi.training.rollout import rollout


class Trainer:
    def __init__(self, system, pool: InstancePool, run_name: str, evaluate_fn=None):
        cfg = system.cfg
        tc = cfg.train
        self.system, self.pool, self.cfg = system, pool, cfg
        self.objective = LongHorizonObjective(cfg, system.raceline, system.footprint, system.map_geom)
        self.H = req(tc.horizon, "train.horizon")
        self.B = req(tc.batch_size, "train.batch_size")
        self.K = req(cfg.step_mppi.num_samples_train, "step_mppi.num_samples_train")
        self.iterations = req(tc.iterations, "train.iterations")
        self.grad_clip = float(req(tc.grad_clip, "train.grad_clip"))
        if req(tc.optimizer, "train.optimizer") != "adam":
            raise NotImplementedError("only Adam is wired")
        p = system.params
        self.optimizer = torch.optim.Adam([
            {"params": system.policy.parameters(), "lr": float(req(tc.lr_policy, "train.lr_policy")),
             "weight_decay": float(req(tc.weight_decay, "train.weight_decay"))},
            {"params": [p.phi_raw], "lr": float(req(tc.lr_cost, "train.lr_cost"))},
            {"params": [p.lambda_raw], "lr": float(req(tc.lr_temperature, "train.lr_temperature"))},
        ])
        self.scheduler = None
        if tc.lr_schedule == "cosine":
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=self.iterations,
                                                                        eta_min=0.0)
        elif tc.lr_schedule != "constant":
            raise ValueError(f"train.lr_schedule must be constant|cosine, got {tc.lr_schedule}")
        self.gen = torch.Generator().manual_seed(int(req(cfg.seed, "seed")))
        self.run_dir = PROJECT_ROOT / cfg.paths.run_dir / run_name
        self.run_dir.mkdir(parents=True, exist_ok=True)
        save_config(cfg, self.run_dir / "config.yaml")
        self.evaluate_fn = evaluate_fn
        if bool(tc.compile):
            from step_mppi.dynamics.integrators import enable_compile
            enable_compile()
        self.ema_decay = float(tc.ema_decay)
        self._learned = [q for g in self.optimizer.param_groups for q in g["params"]]
        self.ema = [q.detach().clone() for q in self._learned] if self.ema_decay > 0 else None
        self.refresher = None
        if int(tc.refresh_every):
            from step_mppi.training.refresh import OnPolicyRefresher
            self.refresher = OnPolicyRefresher(system, cfg, int(req(cfg.seed, "seed")) + 1000)

    def step(self) -> dict:
        batch = self.pool.sample(self.B, self.gen).to(self.cfg.device)
        ro, ent = rollout(self.system, batch, self.H, self.K, self.objective.v_scale, self.gen)
        loss, logs = self.objective(ro, ent, batch.privileged)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        params = [q for g in self.optimizer.param_groups for q in g["params"]]
        gn = torch.nn.utils.clip_grad_norm_(params, self.grad_clip)
        logs["grad_norm"] = float(gn)
        # numerical safeguard (not in the paper): never apply a non-finite update
        logs["skipped"] = int(not torch.isfinite(gn) or not torch.isfinite(loss))
        if not logs["skipped"]:
            self.optimizer.step()
            if self.ema is not None:
                with torch.no_grad():
                    for e, q in zip(self.ema, self._learned):
                        e.mul_(self.ema_decay).add_(q.detach(), alpha=1 - self.ema_decay)
        if self.scheduler is not None:
            self.scheduler.step()
        logs.update({f"w_{k}": v for k, v in self.system.params.as_dict()["weights"].items()})
        logs["temperature"] = self.system.params.as_dict()["temperature"]
        logs["std_a"], logs["std_ddelta"] = (float(s) for s in ro.stds.detach().mean((0, 1)))
        logs["mean_speed"] = float(ro.states[..., 3].detach().mean())
        return logs

    @contextlib.contextmanager
    def ema_weights(self):
        """Temporarily load the EMA values (checkpoints and evaluations; the optimizer state in a
        checkpoint still belongs to the raw values)."""
        if self.ema is None:
            yield
            return
        with torch.no_grad():
            raw = [q.detach().clone() for q in self._learned]
            for e, q in zip(self.ema, self._learned):
                q.copy_(e)
        try:
            yield
        finally:
            with torch.no_grad():
                for r, q in zip(raw, self._learned):
                    q.copy_(r)

    def train(self) -> Path:
        log_path = self.run_dir / "train_log.csv"
        writer, f = None, open(log_path, "w", newline="")
        tc = self.cfg.train
        ck_every = int(req(tc.checkpoint_every, "train.checkpoint_every"))
        ev_every = int(req(tc.eval_every, "train.eval_every"))
        t0 = time.time()
        for it in range(1, self.iterations + 1):
            logs = self.step()
            logs["iteration"], logs["wall_s"] = it, round(time.time() - t0, 2)
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(logs.keys()))
                writer.writeheader()
            writer.writerow(logs)
            f.flush()
            if it == 1 or it % tc.log_every == 0:
                obs_pen = logs.get("pen_obstacle", 0.0) + logs.get("pen_obstacle_fp", 0.0)
                bnd_pen = logs.get("pen_boundary", 0.0) + logs.get("pen_wall_fp", 0.0)
                print(f"[it {it}] loss={logs['loss']:.4f} track={logs['track_pos']:.3f} "
                      f"obs={obs_pen:.3f} bnd={bnd_pen:.3f} prog={logs.get('progress', 0.0):.3f} "
                      f"H={logs['entropy']:.3f} lam={logs['temperature']:.3f} "
                      f"v={logs['mean_speed']:.2f} |g|={logs['grad_norm']:.2f} ({logs['wall_s']}s)", flush=True)
            if self.refresher is not None and it % self.refresher.every == 0 and it < self.iterations:
                t1 = time.time()
                n = self.refresher.refresh(self.pool)
                print(f"[refresh it {it}] replaced {n} instances with on-policy states ({time.time() - t1:.1f}s)",
                      flush=True)
            if ck_every and it % ck_every == 0:
                with self.ema_weights():
                    save_checkpoint(self.run_dir / f"ckpt_{it:06d}.pt", self.system, self.optimizer, it)
            if ev_every and self.evaluate_fn is not None and it % ev_every == 0:
                with self.ema_weights():
                    self.evaluate_fn(self.system, self.run_dir / f"eval_{it:06d}")
        with self.ema_weights():
            save_checkpoint(self.run_dir / "ckpt_final.pt", self.system, self.optimizer, self.iterations)
        f.close()
        return self.run_dir
