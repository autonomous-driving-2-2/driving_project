#!/bin/bash
# rl_loop2.sh NAME ITERS [ppo args...]: like rl_loop.sh plus
#  - hard-example replay: seeds that failed in the previous collection are collected again (up to 8)
#  - per-seed timing / friction randomisation (ROS latency, jitter, actuation delay, mu)
#  - evaluation on 24 seeds x 10 laps every 3 iterations
cd /home/misys/forza_ws/mppi_base_planner
N=$1; IT=$2; shift 2
D=runs/rl/$N; mkdir -p $D
[ -f $D/a0.pt ] || cp ${INIT:-../share_student/student_rl_g3_a12.pt} $D/a0.pt
EVAL_SEEDS="7 42 100 2026 5 301 302 303 304 305 11 23 401 402 403 404 405 406 407 408 409 410 411 412"
pick() { local a=($@); echo ${a[$((RANDOM % ${#a[@]}))]}; }
collect() {  # collect K DIR
  local k=$1 dir=$2; mkdir -p $dir
  local replay=""
  [ $k -gt 0 ] && replay=$(grep -l "events=\['" $D/it$((k-1))/s*.log 2>/dev/null | sed 's|.*/s\([0-9]*\)\.log|\1|' | shuf -n 8 --random-source=<(yes $k))
  local seeds="$replay"; local j=0
  while [ $(echo $seeds | wc -w) -lt 24 ]; do seeds="$seeds $((20000 + k*100 + j))"; j=$((j+1)); done
  for s in $seeds; do
    lat=$(pick 25 30 35); ad=$(pick 5 10 15 20); jit=$(pick 0.3 0.45 0.6)
    python3 evaluate.py --run runs/t227 --ckpt planner_t227.pt --seeds $s --laps 4 --obstacles 5 --gap --hold-bonus 200 \
      --cost-w raceline_lat=6 collision=20 --latency $lat 10 --pp-hz 40 --pp-jitter $jit --act-delay $ad --mu-rand 0.9 1.05 \
      --ctrl teacher --ctrl-device cpu --student $D/a$k.pt --stop-perturb 0.002 --ppo-sigma ckpt --ppo-record $dir/s$s.npz \
      --grid-reward --map berlin --controller cpp_pp --threads 1 > $dir/s$s.log 2>&1 &
  done
  wait
}
start=0; while [ -f $D/a$((start+1)).pt ]; do start=$((start+1)); done
for k in $(seq $start $((IT-1))); do
  t0=$(date +%s)
  collect $k $D/it$k
  python3 ppo_cleanrl.py --data "$D/it$k/*.npz" --actor $D/a$k.pt --ref $D/a0.pt --critic $D/critic.pt --out $D/a$((k+1)).pt --cuda false "$@" > $D/ppo$k.log 2>&1
  echo "it $k $(head -1 $D/ppo$k.log) | replay $(grep -l "events=\['" $D/it$k/s*.log | wc -l) failing seeds | $(( $(date +%s)-t0 ))s" >> $D/progress.log
  if [ $(( (k+1) % 3 )) -eq 0 ]; then
    SEEDS="$EVAL_SEEDS" EXTRA= rl_grid/evalstu.sh $D/a$((k+1)).pt ${N}_a$((k+1)) > /dev/null 2>&1
    echo "eval a$((k+1)): $(python3 rl_grid/evsum.py ${N}_a$((k+1)))" >> $D/progress.log
  fi
done
