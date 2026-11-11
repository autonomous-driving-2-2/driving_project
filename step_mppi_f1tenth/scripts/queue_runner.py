#!/usr/bin/env python3
"""Tuning-campaign queue: keeps N slots busy with train -> evaluate jobs.

A job is a YAML file in ``runs/campaign/queue/``:
    name: v3a
    configs: [configs/default.yaml, configs/provisional_test.yaml, configs/v3_base.yaml, runs/campaign/overlays/v3a.yaml]
    threads: 4
    seeds: [2026, 7]          # final evaluation seeds (10 laps each)
    resume: null              # optional checkpoint to start from
Files are claimed in name order (moved to running/, then done/). Every finished job appends
one JSON line to ``runs/campaign/results.jsonl``.

    python3 scripts/queue_runner.py --slots 3
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CAMP = ROOT / "runs" / "campaign"


def launch(job_file: Path) -> subprocess.Popen:
    job = yaml.safe_load(open(job_file))
    name = job["name"]
    log = open(CAMP / "logs" / f"{name}.log", "w")
    cfgs = " ".join(job["configs"])
    th = int(job.get("threads", 4))
    seeds = " ".join(str(s) for s in job.get("seeds", [2026, 7]))
    resume = f"--resume {job['resume']}" if job.get("resume") else ""
    cmd = (f"set -e; cd {ROOT}; "
           f"python3 scripts/train.py --config {cfgs} --run {name} --threads {th} {resume}; "
           f"CK=$(python3 scripts/select_ckpt.py {name}); "
           f"OMP_NUM_THREADS={th} python3 scripts/evaluate.py --config {cfgs} --checkpoint $CK "
           f"--seeds {seeds} --laps 10 --out runs/{name}/eval_final; "
           f"python3 scripts/queue_runner.py --record {name}")
    return subprocess.Popen(["bash", "-c", cmd], stdout=log, stderr=subprocess.STDOUT)


def record(name: str) -> None:
    summ = json.load(open(ROOT / "runs" / name / "eval_final" / "summary.json"))
    rows = list(summ.values())
    laps = sum(r["laps"] for r in rows)
    clean = [r for r in rows if r["mean_clean_lap_s"] is not None]
    n_clean = sum(round(r["success_rate"] * r["laps"]) for r in rows)
    mean_lap = (sum(r["mean_clean_lap_s"] * round(r["success_rate"] * r["laps"]) for r in clean) / n_clean
                if n_clean else None)
    out = {"name": name, "time": time.strftime("%m-%d %H:%M"), "success": round(n_clean / laps, 3),
           "mean_clean_lap_s": round(mean_lap, 3) if mean_lap else None,
           "obstacle": sum(r["collisions_obstacle"] for r in rows), "wall": sum(r["collisions_wall"] for r in rows),
           "stuck": sum(r["stuck"] for r in rows), "timeouts": sum(r["timeouts"] for r in rows),
           "per_seed": {s: [r["success_rate"], r["mean_clean_lap_s"]] for s, r in summ.items()},
           "latency_ms": rows[0]["latency_ms_mean"]}
    sel = ROOT / "runs" / name / "selected_ckpt.json"
    if sel.exists():
        out["ckpt"] = json.load(open(sel))["selected"]
    with open(CAMP / "results.jsonl", "a") as f:
        f.write(json.dumps(out) + "\n")
    print(json.dumps(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slots", type=int, default=3)
    ap.add_argument("--record", default=None)
    a = ap.parse_args()
    if a.record:
        record(a.record)
        return
    for d in ("queue", "running", "done", "failed", "logs", "overlays"):
        (CAMP / d).mkdir(parents=True, exist_ok=True)
    running: dict[str, tuple[subprocess.Popen, Path]] = {}
    while True:
        if (CAMP / "STOP").exists():
            print("STOP file found; waiting for running jobs only", flush=True)
        for name, (p, f) in list(running.items()):
            if p.poll() is not None:
                dest = CAMP / ("done" if p.returncode == 0 else "failed") / f.name
                f.rename(dest)
                print(f"[{time.strftime('%H:%M:%S')}] {name} finished rc={p.returncode}", flush=True)
                del running[name]
        if not (CAMP / "STOP").exists():
            for f in sorted((CAMP / "queue").glob("*.yaml")):
                if len(running) >= a.slots:
                    break
                dest = CAMP / "running" / f.name
                f.rename(dest)
                name = yaml.safe_load(open(dest))["name"]
                running[name] = (launch(dest), dest)
                print(f"[{time.strftime('%H:%M:%S')}] started {name}", flush=True)
        if not running and (CAMP / "STOP").exists():
            break
        time.sleep(10)


if __name__ == "__main__":
    sys.exit(main())
