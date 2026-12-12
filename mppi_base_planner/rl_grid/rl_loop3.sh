#!/bin/bash
# rl_loop3.sh NAME ITERS [ppo args...]
#  - failed-seed replay (up to 8 seeds from the previous collection)
#  - half of the seeds start like ROS (map origin, standstill: --start-pose 0 0 0), so the first lap is trained too
#  - COLLECT_EXTRA: extra evaluate.py flags for collection (perturbations)
#  - eval every 3 iterations: 24 seeds x 10 laps, raceline start and ROS start
cd /home/misys/forza_ws/mppi_base_planner
N=$1; IT=$2; shift 2
D=runs/rl/$N; mkdir -p $D
[ -f $D/a0.pt ] || cp ${INIT:-../share_student/student_rl_g6_a15.pt} $D/a0.pt
EVAL_SEEDS="7 42 100 2026 5 301 302 303 304 305 11 23 401 402 403 404 405 406 407 408 409 410 411 412"
collect() {
  local k=$1 dir=$2; mkdir -p $dir
  local replay=""
  [ $k -gt 0 ] && replay=$(grep -l "events=\['" $D/it$((k-1))/s*.log 2>/dev/null | sed 's|.*/s\([0-9]*\)\.log|\1|' | shuf -n 8 --random-source=<(yes $k))
  local seeds="$replay"; local j=0
  while [ $(echo $seeds | wc -w) -lt 24 ]; do seeds="$seeds $((30000 + k*100 + j))"; j=$((j+1)); done
  for s in $seeds; do
    sp=""; [ $((s % 2)) -eq 0 ] && sp="--start-pose 0 0 0"
    python3 evaluate.py --run runs/t227 --ckpt planner_t227.pt --seeds $s --laps 4 --obstacles 5 --gap --hold-bonus 200 \
      --cost-w raceline_lat=6 collision=20 --latency 30 10 --pp-hz 40 --pp-jitter 0.45 --act-delay 10 $sp \
      --ctrl teacher --ctrl-device cpu --student $D/a$k.pt $COLLECT_EXTRA --ppo-sigma ckpt --ppo-record $dir/s$s.npz \
      --grid-reward --map berlin --controller cpp_pp --threads 1 > $dir/s$s.log 2>&1 &
  done
  wait
}
start=0; while [ -f $D/a$((start+1)).pt ]; do start=$((start+1)); done
for k in $(seq $start $((IT-1))); do
  t0=$(date +%s)
  collect $k $D/it$k
  python3 ppo_cleanrl.py --data "$D/it$k/*.npz" --actor $D/a$k.pt --ref $D/a0.pt --critic $D/critic.pt --out $D/a$((k+1)).pt --cuda false "$@" > $D/ppo$k.log 2>&1
  echo "it $k $(head -1 $D/ppo$k.log) | failing seeds $(grep -l "events=\['" $D/it$k/s*.log | wc -l) | $(( $(date +%s)-t0 ))s" >> $D/progress.log
  if [ $(( (k+1) % 3 )) -eq 0 ]; then
    SEEDS="$EVAL_SEEDS" EXTRA= rl_grid/evalstu.sh $D/a$((k+1)).pt ${N}_a$((k+1)) > /dev/null 2>&1
    SEEDS="$EVAL_SEEDS" EXTRA="--start-pose 0 0 0" rl_grid/evalstu.sh $D/a$((k+1)).pt ${N}_o$((k+1)) > /dev/null 2>&1
    echo "eval a$((k+1)): $(python3 rl_grid/evsum.py ${N}_a$((k+1))) // ROS-start: $(python3 rl_grid/evsum.py ${N}_o$((k+1)))" >> $D/progress.log
  fi
done
