"""student 증류 학습: --data 의 npz (evaluate.py --student ... --record) 전부 모아 teacher 명령 회귀.

python train_student.py --data runs/student/d0/*.npz --out runs/student/s0.pt [--init 이전.pt] [--epochs 30]
"""

from __future__ import annotations

import argparse
import glob
import time

import numpy as np
import torch
import torch.nn.functional as F

from student_ctrl import OUT_SCALE, StudentNet


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--init", default=None)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--w-steer", type=float, default=4.0, help="조향 오차 가중 (정규화 단위)")
    ap.add_argument("--hid", type=int, default=128)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--aug", type=float, default=0.0, help="입력 증강 세기: 라이다 잡음 σ = aug·0.02 (정규화), 빔 탈락 aug·3%, 경로 잡음 aug·0.01")
    ap.add_argument("--imu-aug", type=float, nargs=2, default=None, metavar=("SIG_R", "SIG_A"),
                    help="학습 때 IMU 입력에 더할 잡음 σ (yaw rate rad/s, 가속도 m/s²) — ROS 브리지/실차 IMU 잡음 대비")
    ap.add_argument("--w-near", type=float, default=0.0,
                    help="장애물 가까운 샘플 가중: 1 + w_near · [앞쪽 ±15° 라이다 최소 < 2 m] (어려운 상황 비중 ↑)")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    files = sorted({f for p in a.data for f in glob.glob(p)})
    D = [np.load(f) for f in files]
    sc = torch.tensor(np.concatenate([d["scan"] for d in D]))
    vec = torch.tensor(np.concatenate([d["vec"] for d in D]))
    y = torch.tensor(np.concatenate([d["y"] for d in D])) / torch.tensor(OUT_SCALE)
    n = len(y)
    print(f"files {len(files)} samples {n}", flush=True)
    perm = torch.randperm(n)
    nv = max(n // 20, 1)
    iv, it = perm[:nv], perm[nv:]
    net = StudentNet(n_vec=vec.shape[1], hid=a.hid).to(a.device)
    if a.init:
        net.load_state_dict(torch.load(a.init, map_location="cpu", weights_only=False)["model"])
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd)
    steps = a.epochs * max(len(it) // a.bs, 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps)
    w = torch.tensor([a.w_steer, 1.0], device=a.device)
    nb = sc.shape[1]
    ang = torch.linspace(-2.35, 2.35, nb)
    front = sc[:, ang.abs() < 0.26].min(1).values * 10.0                  # [m]
    sw = 1.0 + a.w_near * (front < 2.0).float()
    print(f"near-obstacle samples {(front < 2.0).float().mean():.3f}", flush=True)
    sc, vec, y, sw = sc.to(a.device), vec.to(a.device), y.to(a.device), sw.to(a.device)

    def loss_on(idx, aug=0.0):
        s_, v_ = sc[idx], vec[idx]
        if aug > 0:
            s_ = s_ + aug * 0.02 * torch.randn_like(s_)
            s_ = torch.where(torch.rand_like(s_) < aug * 0.03, torch.ones_like(s_), s_).clamp(0, 1)
            v_ = v_ + aug * 0.01 * torch.randn_like(v_)
        if aug > 0 and a.imu_aug is not None:
            sig = torch.tensor([a.imu_aug[0] / 3.0, a.imu_aug[1] / 10.0, a.imu_aug[1] / 10.0], device=v_.device)
            v_ = torch.cat([v_[:, :3] + torch.randn_like(v_[:, :3]) * sig, v_[:, 3:]], 1)
        p = net(s_, v_)
        l = (F.smooth_l1_loss(p, y[idx], reduction="none", beta=0.05) * w).sum(-1)
        return (l * sw[idx]).sum() / sw[idx].sum() / 2, p

    t0 = time.time()
    for ep in range(a.epochs):
        net.train()
        q = it[torch.randperm(len(it))]
        tot = 0.0
        for b in range(0, len(q) - a.bs + 1, a.bs):
            l, _ = loss_on(q[b:b + a.bs], a.aug)
            opt.zero_grad(); l.backward(); opt.step(); sched.step()
            tot += float(l.detach())
        net.eval()
        with torch.no_grad():
            lv, p = loss_on(iv)
            err = (p - y[iv]).abs().mean(0) * torch.tensor(OUT_SCALE, device=a.device)
        if ep % 5 == 4 or ep == a.epochs - 1:
            print(f"ep {ep + 1} train {tot / max(len(q) // a.bs, 1):.4f} val {float(lv):.4f} "
                  f"|e_steer| {float(err[0]):.4f} rad |e_speed| {float(err[1]):.3f} m/s  {time.time() - t0:.0f}s", flush=True)
    torch.save({"model": net.cpu().state_dict(), "net_kw": {"n_vec": vec.shape[1], "hid": a.hid},
                "files": files, "n": n}, a.out)


if __name__ == "__main__":
    main()
