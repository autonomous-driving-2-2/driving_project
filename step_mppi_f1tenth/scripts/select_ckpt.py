#!/usr/bin/env python3
"""Pick the checkpoint with the best periodic validation evaluation of a run.

Ranking: success rate, then fewer collisions, then mean clean lap time. Validation runs are
the ``runs/<run>/eval_<iteration>/`` directories written by ``train.eval_every`` (seeds from
``eval.seeds``, which should differ from the final test seeds). Prints the checkpoint path;
falls back to ckpt_final.pt when there is no validation result.

    python3 scripts/select_ckpt.py r5a
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    run = ROOT / "runs" / sys.argv[1]
    best, best_key = run / "ckpt_final.pt", None
    rows = []
    for d in sorted(run.glob("eval_0*")):
        it = int(d.name.split("_")[1])
        res = [json.load(open(f)) for f in d.glob("eval_seed*.json")]
        if not res:
            continue
        laps = sum(r["laps"] for r in res)
        succ = sum(r["success_rate"] * r["laps"] for r in res) / laps
        coll = sum(r["collisions_obstacle"] + r["collisions_wall"] + r["stuck"] for r in res)
        lap = [r["mean_clean_lap_s"] for r in res if r["mean_clean_lap_s"]]
        key = (round(succ, 3), -coll, -(sum(lap) / len(lap) if lap else 99.0))
        ck = run / f"ckpt_{it:06d}.pt"
        rows.append((it, key))
        if ck.exists() and (best_key is None or key > best_key):
            best, best_key = ck, key
    with open(run / "selected_ckpt.json", "w") as f:
        json.dump({"selected": best.name, "validation": rows}, f)
    print(best)


if __name__ == "__main__":
    main()
