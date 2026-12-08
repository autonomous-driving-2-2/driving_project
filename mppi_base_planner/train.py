"""플래너 학습 (MPPI 증류). 차는 굴리지 않고 경로 자체만 PathCost 로 채점한다.

한 반복:
  풀에서 상태 B 개 → 모델이 링별 (θ, v) 평균·분산
  → 교사 MPPI: 지금 모델 평균 주위로 K_train 개 샘플 (σ = explore_sigma) → PathCost → softmax(−cost / distill_lam)
     → 묶음 선택 (teacher_gap) 한 묶음의 가중평균·가중분산 = 정답
  → loss = Σ ((평균 − 정답) / norm)² + distill_var_coef · (log 분산 − log 정답 분산)²

풀: 레이스라인 주변 무작위 상태 (일부는 장애물 1~7 m 앞). refresh_every 마다 지금 플래너 + C++ PP 로 Gym 을 몰아
실제로 마주친 상태로 일부 교체. eval_every 마다 체크포인트 저장 + Gym 랩 주행 평가.

    python3 train.py --config configs/train_t227.yaml --run <이름> [--set train.iterations=3000 ...]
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

from closed_loop import PlannerEnv, collect, evaluate, make_pp, summary_line
from gap_select import batch_group_targets
from planner import ROOT, build, load_cfg, make_planner, make_world, set_key
from mppi_sampling import sample_noise
from sim.obstacles import boxes_to_tensor, min_clearance_to_boxes
from world import World, cost_ctx, model_inputs, stack_obs


# ------------------------------------------------------------------------------ 풀
def make_pool(world: World, n: int, seed: int, tc: dict) -> dict:
    """무작위 시작 상태 n 개. 장애물 배치 하나당 per_layout 개, ahead_prob 확률로 장애물 ahead_range m 앞."""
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


def load_pool(world: World, cfg: dict) -> dict:
    """맵 하나의 풀: runs/_pools 캐시가 있으면 읽고, 없으면 만들어 저장."""
    tc = cfg["train"]
    tag = "" if world.map_name == "hyhall12" else f"_{world.map_name}"
    f = ROOT / "runs" / "_pools" / f"pool_{tc['pool_size']}_{tc['pool_key']}{tag}.pt"
    if f.exists():
        return {k: v for k, v in torch.load(f).items() if k not in ("obs", "obs_mask")}   # 예전 캐시의 검출 점은 버림
    t0 = time.time()
    p = make_pool(world, tc["pool_size"], cfg["seed"] + 100, tc)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(f"{f}.{os.getpid()}.tmp")
    torch.save(p, tmp)
    tmp.replace(f)
    print(f"pool {world.map_name} {tc['pool_size']} made in {time.time() - t0:.0f}s", flush=True)
    return p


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
    """모델 평균이 '레이스라인을 링 위 점으로 바꾼 경로' 를 내도록 짧게 지도학습 (출발점 잡기)."""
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


# ----------------------------------------------------------------------------- 학습
def train(cfg: dict, run: Path):
    tc = cfg["train"]
    torch.manual_seed(cfg["seed"])
    maps = list(cfg.get("maps") or ["hyhall12"])
    world, model, cost, log_lam = build(cfg, maps[0])
    with torch.no_grad():   # 처음 분산을 작게: log σ head 의 bias 를 (θ, v) 별 값으로, weight 는 줄여 입력에 덜 흔들리게
        model.log_std_head.weight.mul_(0.1)
        model.log_std_head.bias.view(-1, 2)[:] = torch.tensor(cfg["planner"]["init_log_std"], dtype=torch.float32)
    worlds = {maps[0]: world} | {m: make_world(cfg, m) for m in maps[1:]}
    pps = {m: make_pp(cfg, w) for m, w in worlds.items()}
    run.mkdir(parents=True, exist_ok=True)
    with open(run / "config.yaml", "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    # 맵마다 풀을 이어 붙임. spans = 맵별 구간 (풀 갱신 때 같은 맵 상태끼리 바꿈)
    pools, spans = [], {}
    for m, w in worlds.items():
        p = load_pool(w, cfg)
        n0 = sum(x["v0"].shape[0] for x in pools)
        spans[m] = (n0, n0 + p["v0"].shape[0])
        pools.append(p)
    pool = {k: torch.cat([p[k] for p in pools]) for k in pools[0]}
    N = pool["v0"].shape[0]

    opt = torch.optim.Adam(model.parameters(), lr=tc["lr_policy"])
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: 0.5 * (1 + math.cos(math.pi * min(i / tc["iterations"], 1.0))) * 0.95 + 0.05)
    rng = np.random.default_rng(cfg["seed"])
    if tc.get("warm_iters"):
        warm_start(model, pool, cost.radii, tc, rng)
    # 계산 장치: 모델·cost (교사 MPPI) 는 dev, 풀·관측 정규화·묶음 분류·Gym 주행은 CPU
    dev = torch.device(cfg.get("device", "cpu"))
    model.to(dev)
    cost.to(dev)
    ema_decay = tc.get("ema_decay") or 0.0
    ema_model = copy.deepcopy(model) if ema_decay else model
    planner = make_planner(cfg, ema_model, cost, log_lam, world, str(dev), seed=cfg["seed"])   # 풀 갱신·평가용
    var_explore = (torch.tensor(tc["explore_sigma"], dtype=torch.float32) ** 2).to(dev)
    noise = cfg["planner"]["noise"]
    gen = torch.Generator(device=dev).manual_seed(cfg["seed"])
    norm = torch.tensor(tc.get("distill_norm", [0.1, 1.0]), device=dev)   # θ 0.1 rad ~ v 1 m/s
    log = open(run / "train_log.jsonl", "a")
    evals = []
    t_start = time.time()
    for it in range(1, tc["iterations"] + 1):
        model.train()
        idx = torch.from_numpy(rng.choice(N, tc["batch_size"], replace=False))
        b = {k: v[idx] for k, v in pool.items()}
        scan_in, x_in = model_inputs(model, b)
        mean, var = model(scan_in.to(dev), x_in.to(dev))
        ctx = {k: v.to(dev) for k, v in cost_ctx(b).items()}
        with torch.no_grad():                                            # 교사 MPPI
            eps = sample_noise((mean.shape[0], tc["K_train"], *mean.shape[1:]), gen, noise, device=dev)
            eps[:, 0] = 0.0                                              # 중심 경로도 후보에 포함
            s = mean.detach().unsqueeze(1) + var_explore.sqrt() * eps
            costs = cost(s, ctx)
            w = torch.softmax(-costs / tc["distill_lam"], dim=1)
            if tc.get("teacher_gap"):
                tgt, tgt_var = batch_group_targets(s, costs, ctx, cost, tc["distill_lam"], cost.radii, world.beam_angles)
            else:
                tgt = (w[..., None, None] * s).sum(1)
                tgt_var = (w[..., None, None] * (s - tgt.unsqueeze(1)) ** 2).sum(1)
            tgt_var = tgt_var.clamp_min(1e-4)
        J = cost(mean.unsqueeze(1), ctx).mean()                          # 평균 경로 cost (로그용)
        loss = (((mean - tgt) / norm) ** 2).sum((-1, -2)).mean() \
            + tc["distill_var_coef"] * ((var.log() - tgt_var.log()) ** 2).mean()
        ent = 0.5 * var.log().sum((-1, -2)).mean()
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
                f = cost.feature_values(mean[:, None], ctx)               # 평균 경로의 항목별 값
                blocked = float((f["bubble"] > 0).float().mean())         # 평균 경로가 버블을 침범한 상태 비율
            row = {"it": it, "J": round(float(J.detach()), 4), "ent": round(float(ent.detach()), 3), "gn": round(float(gn), 3),
                   "ess": round(float(1.0 / (w ** 2).sum(-1).mean()), 1), "blocked": round(blocked, 3),
                   "mean_path": {k: round(float(v.mean()), 4) for k, v in f.items()},
                   "std_theta": round(float(var[..., 0].sqrt().mean()), 4),
                   "std_v": round(float(var[..., 1].sqrt().mean()), 4), "t": round(time.time() - t_start)}
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(f"it {it} J {row['J']} blocked {row['blocked']} ess {row['ess']} σθ {row['std_theta']} "
                  f"σv {row['std_v']} v̄ {-10 * row['mean_path']['speed_reward']:.2f} gn {row['gn']} t {row['t']}s",
                  flush=True)

        if tc["refresh_every"] and it % tc["refresh_every"] == 0 and it < tc["iterations"]:
            ema_model.eval()
            for m, wd in worlds.items():
                a0, a1 = spans[m]
                nr = int(tc["refresh_fraction"] * (a1 - a0))
                rows, boxes = collect(wd, planner, pps[m], nr, seed=cfg["seed"] * 1000 + it, stride=tc["refresh_stride"])
                new = rows_to_pool(rows, boxes)
                ridx = torch.from_numpy(a0 + rng.choice(a1 - a0, nr, replace=False))
                for k in pool:
                    pool[k][ridx] = new[k].to(pool[k].dtype)

        if it % tc["eval_every"] == 0 or it == tc["iterations"]:
            ck = run / f"ckpt_{it:06d}.pt"
            torch.save({"model": ema_model.state_dict(), "raw": {"model": model.state_dict()}, "it": it}, ck)
            ema_model.eval()
            res, per_map = [], {}
            for m, wd in worlds.items():
                rm = [evaluate(wd, planner, pps[m], s, tc["eval_laps"]) for s in tc["eval_seeds"]]
                for r in rm:
                    r.pop("traj")
                per_map[m] = summary_line(rm)
                res += rm
            line = summary_line(res) | {"it": it, "ckpt": ck.name}
            if len(worlds) > 1:
                line["maps"] = per_map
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
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", nargs="+", default=["configs/train_t227.yaml"])
    ap.add_argument("--run", required=True, help="결과 폴더 runs/<이름>")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device", default=None, help="모델·교사 MPPI 계산 장치 (기본: 설정 device)")
    ap.add_argument("--set", nargs="*", default=[], help="설정 덮어쓰기 a.b=값")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    cfg = load_cfg(a.config)
    for kv in a.set:
        set_key(cfg, kv)
    if a.device:
        cfg["device"] = a.device
    train(cfg, ROOT / "runs" / a.run)


if __name__ == "__main__":
    main()
