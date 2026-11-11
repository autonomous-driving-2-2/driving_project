"""Plots: evaluation trajectory on the track, and training curves."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def plot_track(ax, raceline) -> None:
    x, y, psi = raceline.x.numpy(), raceline.y.numpy(), raceline.psi.numpy()
    nx, ny = -np.sin(psi), np.cos(psi)
    dl, dr = raceline.d_left.numpy(), raceline.d_right.numpy()
    ax.plot(x + nx * dl, y + ny * dl, "k-", lw=0.8)
    ax.plot(x - nx * dr, y - ny * dr, "k-", lw=0.8)
    ax.plot(x, y, "--", color="0.6", lw=0.8)


def plot_eval(raceline, eval_dir: Path, seed: int, lap: int | None = None) -> Path:
    eval_dir = Path(eval_dir)
    traj = np.load(eval_dir / f"traj_seed{seed}.npy")
    res = json.load(open(eval_dir / f"eval_seed{seed}.json"))
    layouts = json.load(open(eval_dir / f"layouts_seed{seed}.json"))
    fig, ax = plt.subplots(figsize=(8, 8))
    plot_track(ax, raceline)
    sel = traj if lap is None else traj[traj[:, 6] == lap - 1]
    sc = ax.scatter(sel[:, 1], sel[:, 2], c=sel[:, 3], s=2, cmap="viridis")
    fig.colorbar(sc, ax=ax, label="speed [m/s]")
    boxes = layouts[(lap - 1) if lap else 0]
    for (bx, by, th, ln, wd) in boxes:
        c, s = np.cos(th), np.sin(th)
        corners = np.array([[ln, wd], [ln, -wd], [-ln, -wd], [-ln, wd], [ln, wd]]) / 2
        pts = corners @ np.array([[c, s], [-s, c]]) + [bx, by]
        ax.fill(pts[:, 0], pts[:, 1], color="#d95926")
    for rec in res["lap_records"]:
        if lap is not None and rec["lap"] != lap:
            continue
        for e in rec["events"]:
            ax.plot(e["x"], e["y"], "x", color="#3987e5" if e["kind"] == "wall" else "red", ms=9)
    ax.set_aspect("equal")
    ax.set_title(f"seed {seed}  success {res['success_rate']}  mean clean lap {res['mean_clean_lap_s']}")
    out = eval_dir / f"eval_seed{seed}{'' if lap is None else f'_lap{lap}'}.png"
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_training(log_csv: Path) -> Path:
    rows = list(csv.DictReader(open(log_csv)))
    it = [int(r["iteration"]) for r in rows]
    keys = [k for k in ("loss", "track_pos", "pen_boundary", "pen_obstacle", "entropy", "temperature",
                        "mean_speed", "grad_norm") if k in rows[0]]
    fig, axs = plt.subplots(len(keys), 1, figsize=(8, 2 * len(keys)), sharex=True)
    for ax, k in zip(axs, keys):
        ax.plot(it, [float(r[k]) for r in rows])
        ax.set_ylabel(k)
    axs[-1].set_xlabel("iteration")
    out = Path(log_csv).with_suffix(".png")
    fig.savefig(out, dpi=100, bbox_inches="tight")
    plt.close(fig)
    return out
