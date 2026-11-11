"""학습: 고정 가중치 PathCost(mppi_sampling.py)로 정책(model.py)의 링별 (θ, v) 평균·분산을 학습.

한 iteration:
  풀에서 상태 B개 → 정책이 링별 (θ, v) 평균·분산 → K개 샘플 → PathCost로 각 샘플 채점
  → loss = 샘플 cost의 기대값 E[cost] − entropy_coef · 엔트로피 → 역전파 (정책만 학습).
  PathCost의 가중치·λ·버블은 설정 파일 값으로 고정. 차는 굴리지 않는다 (경로 자체만 채점).

풀: 무작위 레이스라인 주변 상태(일부는 장애물 1~7 m 앞)로 시작. refresh_every > 0 이면 그때마다 현재
planner + PP로 Gym을 몰아 실제로 마주친 상태로 일부 교체 (상태 분포용, gradient는 흐르지 않음).
평가: eval_every마다 Gym에서 planner + PP로 랩 주행 (evaluate.py).

    python3 train.py --config configs/base.yaml [configs/overlay.yaml ...] --run p01 [--set key=value ...]
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml

from environment import PlannerEnv, World, cost_ctx, model_inputs, stack_obs
from evaluate import Planner, collect, evaluate, summary_line
from model import PolarPathPolicy
from mppi_sampling import FEATURES, PathCost, sample_and_average, sample_noise
from pure_pursuit import PPParams, PurePursuit

from step_mppi.track.obstacles import boxes_to_tensor, min_clearance_to_boxes  # noqa: E402

ROOT = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------- config
def _merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in (b or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_cfg(paths) -> dict:
    cfg: dict = {}
    for p in paths:
        p = Path(p)
        if not p.is_absolute() and not p.exists():
            p = ROOT / p
        cfg = _merge(cfg, yaml.safe_load(open(p)))
    return cfg


def ring_radii(pc: dict) -> torch.Tensor:
    """지수 간격 링 반지름 r_i = r0 · ratio^i (i = 0..n-1). radii가 직접 주어지면 그 값."""
    if pc.get("radii"):
        return torch.tensor(pc["radii"], dtype=torch.float32)
    return pc["r0"] * pc["ratio"] ** torch.arange(pc["n_rings"], dtype=torch.float32)


def build(cfg: dict):
    pc = cfg["planner"]
    world = World(k_raceline=pc["k_raceline"], rl_spacing=pc["rl_spacing"], rl_start=pc["rl_start"],
                  max_obstacle_points=pc.get("max_obstacle_points", 64))
    radii = ring_radii(pc)
    model = PolarPathPolicy(n_rings=len(radii), k_raceline=pc["k_raceline"], theta_max=pc["theta_max"],
                            v_max=pc["v_max"])
    if pc.get("init_log_std") is not None:
        # 초기 분산을 작게: log σ head의 bias를 (θ, v)별 값으로, weight는 줄여서 입력에 덜 흔들리게
        with torch.no_grad():
            model.log_std_head.weight.mul_(0.1)
            model.log_std_head.bias.view(-1, 2)[:] = torch.tensor(pc["init_log_std"], dtype=torch.float32)
    cc = cfg["cost"]
    cost = PathCost(radii, world.beam_angles, features=cc.get("features") or FEATURES, scales=cc.get("scales"),
                    weights=cc.get("weights"), **cc.get("params", {}))
    lam = cc.get("lam", cfg.get("train", {}).get("lam_init", 1.0))
    log_lam = torch.tensor(math.log(lam))
    pp = PurePursuit(PPParams(**cfg["pp"]))
    return world, model, cost, log_lam, pp


def load_planner(run: Path, ckpt: str | None = None, pp_overrides=(), cost_overrides=None):
    """runs/<run>의 설정 + 체크포인트 → (world, model, cost, log_lam, pp, ckpt_path). 예전(학습형 가중치) 체크포인트도 읽음."""
    cfg = load_cfg([run / "config.yaml"])
    for kv in pp_overrides:
        k, v = kv.split("=")
        cfg["pp"][k] = yaml.safe_load(v)
    if cost_overrides:
        cfg["cost"] = _merge(cfg["cost"], cost_overrides)
    world, model, cost, log_lam, pp = build(cfg)
    ck = run / (ckpt or json.load(open(run / "selected.json"))["ckpt"])
    sd = torch.load(ck, map_location="cpu")
    model.load_state_dict(sd["model"])
    cs = dict(sd["cost"])
    if "logits" in cs:                       # 예전 체크포인트: 학습된 softmax 가중치 → 고정 가중치로
        cs["w"] = torch.softmax(cs.pop("logits"), 0)
    cost.load_state_dict(cs)
    log_lam = torch.as_tensor(sd["log_lam"]).detach().clone()
    model.eval()
    return world, model, cost, log_lam, pp, ck, cfg


# ------------------------------------------------------------------------------ pool
def make_pool(world: World, n: int, seed: int, tc: dict) -> dict:
    """무작위 초기 상태 n개. 레이아웃 하나당 per_layout개, ahead_prob 확률로 장애물 앞 [r0, r1] m."""
    rl = world.raceline
    rng = np.random.default_rng(seed)
    env = PlannerEnv(world, seed=seed)
    sampler = world.layout_sampler(seed)
    ip = tc["init"]
    rows, boxes = [], []
    layout = None
    while len(rows) < n:
        if len(rows) % tc["per_layout"] == 0 or layout is None:
            layout = sampler.sample()
            env.set_obstacles(layout.boxes)
            bt, bm = boxes_to_tensor([layout.boxes], 9)
            s_box = rl.frenet(bt[0, bm[0], :2])[0].numpy()
        if rng.random() < tc["ahead_prob"]:
            s = float(rng.choice(s_box)) - rng.uniform(*tc["ahead_range"])
        else:
            s = rng.uniform(0, rl.length)
        q = rl.interpolate(torch.tensor([s]))
        x0, y0, psi = float(q["x"]), float(q["y"]), float(q["psi"])
        d = float(np.clip(rng.normal(0, ip["lateral_m"]), -float(q["d_right"]) + 0.3, float(q["d_left"]) - 0.3))
        yaw = psi + rng.normal(0, ip["heading_rad"])
        cx, cy = x0 - d * math.sin(psi), y0 + d * math.cos(psi)
        lx, ly = cx + world.offset * math.cos(yaw), cy + world.offset * math.sin(yaw)
        pts = torch.tensor([[cx, cy], [lx, ly]], dtype=torch.float32)
        if float(world.map.wall_distance(pts).min()) < 0.3:
            continue
        if float(min_clearance_to_boxes(pts, bt.expand(2, -1, -1), bm.expand(2, -1)).min()) < 0.35:
            continue
        v = rng.uniform(ip["speed_min"], ip["speed_max"])
        steer = float(np.clip(rng.normal(0, ip["steer_rad"]), -0.4, 0.4))
        env.reset((cx, cy, yaw), v=v, steer=steer, yaw_rate=v * math.tan(steer) / 0.33)
        rows.append(env.observe())
        boxes.append(layout.boxes)
    return rows_to_pool(rows, boxes)


def rows_to_pool(rows: list[dict], boxes: list) -> dict:
    data = stack_obs(rows)
    data["boxes"], data["box_mask"] = boxes_to_tensor(boxes, 9)
    return data


# ------------------------------------------------------------------------ warm start
def raceline_targets(rl_ego: torch.Tensor, radii: torch.Tensor, speed_scale: float):
    """라이다 기준 레이스라인 꺾은선이 각 링과 처음 만나는 점의 (θ, v). rl_ego (B, k, 3) → (B, n, 2)."""
    xy, v = rl_ego[..., :2], rl_ego[..., 2]
    d = xy.norm(dim=-1)                                                  # (B, k)
    out = []
    for r in radii:
        cross = (d[:, :-1] < r) & (d[:, 1:] >= r)
        has = cross.any(-1)
        j = torch.where(has, cross.float().argmax(-1), torch.full_like(has, d.shape[1] - 2, dtype=torch.long))
        jj = j[:, None]
        d0, d1 = d.gather(1, jj)[:, 0], d.gather(1, jj + 1)[:, 0]
        t = ((r - d0) / (d1 - d0).clamp_min(1e-6)).clamp(0, 1)
        p0 = xy.gather(1, jj[..., None].expand(-1, 1, 2))[:, 0]
        p1 = xy.gather(1, (jj + 1)[..., None].expand(-1, 1, 2))[:, 0]
        p = p0 + t[:, None] * (p1 - p0)
        vv = v.gather(1, jj)[:, 0] * (1 - t) + v.gather(1, jj + 1)[:, 0] * t
        out.append(torch.stack([torch.atan2(p[:, 1], p[:, 0]), speed_scale * vv], -1))
    return torch.stack(out, 1)


def warm_start(model, pool, radii, tc, rng):
    """정책 평균이 '레이스라인을 링 위 점으로 바꾼 경로'를 내도록 짧게 지도학습 (출발점 잡기용)."""
    opt = torch.optim.Adam(model.parameters(), lr=tc["warm_lr"])
    N = pool["v0"].shape[0]
    for it in range(1, tc["warm_iters"] + 1):
        idx = torch.from_numpy(rng.choice(N, 128, replace=False))
        b = {k: v[idx] for k, v in pool.items()}
        tgt = raceline_targets(b["rl"], radii, tc["warm_speed_scale"])
        mean, _ = model(*model_inputs(model, b))
        loss = ((mean[..., 0] - tgt[..., 0]) ** 2).mean() + 0.01 * ((mean[..., 1] - tgt[..., 1]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if it % 100 == 0:
            print(f"warm {it} loss {float(loss.detach()):.4f}", flush=True)


# ----------------------------------------------------------------------------- train
def train(cfg: dict, run: Path):
    tc = cfg["train"]
    torch.manual_seed(cfg["seed"])
    world, model, cost, log_lam, pp = build(cfg)
    run.mkdir(parents=True, exist_ok=True)
    with open(run / "config.yaml", "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    pool_file = ROOT / "runs" / "_pools" / f"pool_{tc['pool_size']}_{tc['pool_key']}.pt"
    if pool_file.exists():
        pool = torch.load(pool_file)
    else:
        t0 = time.time()
        pool = make_pool(world, tc["pool_size"], cfg["seed"] + 100, tc)
        pool_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(f"{pool_file}.{os.getpid()}.tmp")
        torch.save(pool, tmp)
        tmp.replace(pool_file)
        print(f"pool {tc['pool_size']} made in {time.time() - t0:.0f}s", flush=True)
    N = pool["v0"].shape[0]

    opt = torch.optim.Adam(model.parameters(), lr=tc["lr_policy"])
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: 0.5 * (1 + math.cos(math.pi * min(i / tc["iterations"], 1.0))) * 0.95 + 0.05)
    gen = torch.Generator().manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    if tc.get("warm_iters"):
        warm_start(model, pool, cost.radii, tc, rng)

    # EMA: 최근 가중치의 지수 이동평균. 체크포인트·평가·풀 갱신은 EMA 쪽을 쓴다 (체크포인트 간 편차 완화)
    ema_decay = tc.get("ema_decay") or 0.0
    ema_model = copy.deepcopy(model) if ema_decay else model
    sigma_min = cfg["planner"].get("sigma_min")
    var_min = None if sigma_min is None else torch.tensor(sigma_min, dtype=torch.float32) ** 2
    if not tc.get("sigma_min_in_train", True):
        var_min = None                                   # 하한은 주행(MPPI 탐색)에만, 학습은 정책 σ 그대로
    var_explore = torch.tensor(tc.get("explore_sigma", [0.25, 0.5]), dtype=torch.float32) ** 2   # 증류 탐색 σ
    noise = cfg["planner"].get("noise", "iid")
    planner = Planner(ema_model, cost, log_lam, cfg["planner"]["K_eval"], seed=cfg["seed"], sigma_min=sigma_min,
                      noise=noise)
    log = open(run / "train_log.jsonl", "a")
    evals = []
    t_start = time.time()
    for it in range(1, tc["iterations"] + 1):
        model.train()
        idx = torch.from_numpy(rng.choice(N, tc["batch_size"], replace=False))
        b = {k: v[idx] for k, v in pool.items()}
        mean, var = model(*model_inputs(model, b))
        if tc.get("loss", "expected") == "distill":
            # MPPI 증류: 현재 평균 주변을 넓은 σ로 샘플링 → 경로 cost로 softmax 가중평균 (= 주행 때 MPPI 결과)
            # → 정책 평균/분산이 그 가중평균/가중분산을 따라가도록 회귀. 샘플링이 국소 최소점을 넘게 해 준다.
            with torch.no_grad():
                ctx = cost_ctx(b)
                eps = sample_noise((mean.shape[0], tc["K_train"], *mean.shape[1:]), gen, noise)
                eps[:, 0] = 0.0                                          # 현재 평균도 후보에 포함
                s = mean.detach().unsqueeze(1) + var_explore.sqrt() * eps
                costs = cost(s, ctx)
                w = torch.softmax(-costs / tc["distill_lam"], dim=1)
                tgt = (w[..., None, None] * s).sum(1)
                tgt_var = (w[..., None, None] * (s - tgt.unsqueeze(1)) ** 2).sum(1).clamp_min(1e-4)
            J = cost(mean.unsqueeze(1), cost_ctx(b)).mean()              # 평균 경로 cost (로그용)
            norm = torch.tensor([0.1, 1.0])                              # θ 0.1 rad ~ v 1 m/s
            loss = (((mean - tgt) / norm) ** 2).sum((-1, -2)).mean() \
                + tc["distill_var_coef"] * ((var.log() - tgt_var.log()) ** 2).mean()
            ent = 0.5 * var.log().sum((-1, -2)).mean()
        else:
            if var_min is not None:
                var = torch.maximum(var, var_min)            # 샘플링 σ 하한: E[cost]가 σ를 0으로 줄이는 것 방지
            _, _, costs, w = sample_and_average(mean, var, tc["K_train"], cost_ctx(b), cost, log_lam.exp(),
                                                generator=gen, noise=noise)
            J = costs.mean()                                 # E[cost]: 샘플 K개 × 배치 평균
            ent = 0.5 * var.log().sum((-1, -2)).mean()
            loss = J - tc["entropy_coef"] * ent
        opt.zero_grad()
        loss.backward()
        gn = nn.utils.clip_grad_norm_(model.parameters(), tc["grad_clip"])
        opt.step()
        sched.step()
        if ema_decay:
            with torch.no_grad():
                for e, p in zip(ema_model.parameters(), model.parameters()):
                    e.lerp_(p, 1.0 - ema_decay)

        if it % tc["log_every"] == 0:
            with torch.no_grad():
                f = cost.feature_values(mean[:, None], cost_ctx(b))       # 평균 경로의 항목별 값
                blocked = float((cost.feature_values(mean[:, None], cost_ctx(b))["bubble"] > 0).float().mean())
            row = {"it": it, "J": round(float(J.detach()), 4), "ent": round(float(ent.detach()), 3), "gn": round(float(gn), 3),
                   "ess": round(float(1.0 / (w ** 2).sum(-1).mean()), 1), "blocked": round(blocked, 3),  # 평균 경로가 버블을 침범한 상태 비율
                   "mean_path": {k: round(float(v.mean()), 4) for k, v in f.items()},
                   "std_theta": round(float(var[..., 0].sqrt().mean()), 4),
                   "std_v": round(float(var[..., 1].sqrt().mean()), 4), "t": round(time.time() - t_start)}
            log.write(json.dumps(row) + "\n"); log.flush()
            print(f"it {it} J {row['J']} blocked {row['blocked']} ess {row['ess']} σθ {row['std_theta']} "
                  f"σv {row['std_v']} v̄ {-10 * row['mean_path']['speed_reward']:.2f} gn {row['gn']} t {row['t']}s",
                  flush=True)

        if tc["refresh_every"] and it % tc["refresh_every"] == 0 and it < tc["iterations"]:
            ema_model.eval()
            nr = int(tc["refresh_fraction"] * N)
            rows, boxes = collect(world, planner, pp, nr, seed=cfg["seed"] * 1000 + it, stride=tc["refresh_stride"])
            new = rows_to_pool(rows, boxes)
            ridx = torch.from_numpy(rng.choice(N, nr, replace=False))
            for k in pool:
                pool[k][ridx] = new[k].to(pool[k].dtype)

        if it % tc["eval_every"] == 0 or it == tc["iterations"]:
            ck = run / f"ckpt_{it:06d}.pt"
            torch.save({"model": ema_model.state_dict(), "cost": cost.state_dict(), "log_lam": log_lam,
                        "raw": {"model": model.state_dict()}, "it": it}, ck)
            ema_model.eval()
            res = [evaluate(world, planner, pp, s, tc["eval_laps"]) for s in tc["eval_seeds"]]
            for r in res:
                r.pop("traj")
            line = summary_line(res) | {"it": it, "ckpt": ck.name}
            evals.append(line)
            print("EVAL", json.dumps(line), flush=True)
            with open(run / "evals.jsonl", "a") as f:
                f.write(json.dumps(line) + "\n")

    best = max(evals, key=lambda e: (e["success"], -(e["obstacle"] + e["wall"] + e["stuck"]),
                                     -(e["mean_clean_lap_s"] or 99)))
    with open(run / "selected.json", "w") as f:
        json.dump(best, f)
    print("SELECTED", json.dumps(best), flush=True)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", nargs="+", default=["configs/base.yaml"])
    ap.add_argument("--run", required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--set", nargs="*", default=[], help="dot.key=value 덮어쓰기")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    cfg = load_cfg(a.config)
    for kv in a.set:
        k, v = kv.split("=", 1)
        d = cfg
        *head, last = k.split(".")
        for h in head:
            d = d.setdefault(h, {})
        d[last] = yaml.safe_load(v)
    train(cfg, ROOT / "runs" / a.run)


if __name__ == "__main__":
    main()
