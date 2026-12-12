#!/bin/bash
# evalstu.sh CKPT TAG [laps]: student on 12 seeds in parallel (python sim, ROS-like timing), 5 obstacles
cd /home/misys/forza_ws/mppi_base_planner
CK=$1; TAG=$2; LAPS=${3:-10}; mkdir -p runs/rl/eval/$TAG
for s in ${SEEDS:-7 42 100 2026 5 301 302 303 304 305 11 23}; do
  python3 evaluate.py --run runs/t227 --ckpt planner_t227.pt --seeds $s --laps $LAPS --obstacles 5 --gap --hold-bonus 200 \
    --cost-w raceline_lat=6 collision=20 --latency 30 10 --pp-hz 40 --pp-jitter 0.45 --act-delay 10 --ctrl teacher --ctrl-device cpu \
    --student $CK $EXTRA --map berlin --controller cpp_pp --threads 1 --out runs/rl/eval/$TAG/s$s.json > runs/rl/eval/$TAG/s$s.log 2>&1 &
done
wait
python3 - $TAG <<'PY'
import json,glob,sys,numpy as np
T=sys.argv[1]; L=[];ev={"obstacle":0,"wall":0,"stuck":0}
for f in sorted(glob.glob(f'runs/rl/eval/{T}/s*.json')):
    d=json.load(open(f))
    for r in d["per_seed"]:
        for k in ev: ev[k]+=r.get(k,0)
        L+= [x for x in r.get("lap_times",[])] if "lap_times" in r else []
    s=d["summary"]; print(f.split('/')[-1], 'clean %.2f'%s["mean_clean_lap_s"], 'obs',s["obstacle"],'wall',s["wall"],'stuck',s["stuck"])
print(T,'events',ev)
PY
