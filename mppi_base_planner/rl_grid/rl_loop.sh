#!/bin/bash
# rl_loop.sh NAME ITERS [ppo args...]: PPO fine-tuning of the #13 student with grid-map reward.
# Controller input unchanged (#13 planner path + lidar + IMU); reward uses our clearance grid.
cd /home/misys/forza_ws/mppi_base_planner
N=$1; IT=$2; shift 2
D=runs/rl/$N; mkdir -p $D
[ -f $D/a0.pt ] || cp ${INIT:-../share_student/student_pr11b_a18.pt} $D/a0.pt
collect() {  # collect K DIR
  local k=$1 dir=$2; mkdir -p $dir
  for j in $(seq 0 23); do
    s=$((10000 + k*100 + j))
    python3 evaluate.py --run runs/t227 --ckpt planner_t227.pt --seeds $s --laps 4 --obstacles 5 --gap --hold-bonus 200 \
      --cost-w raceline_lat=6 collision=20 --latency 30 10 --pp-hz 40 --pp-jitter 0.45 --act-delay 10 --ctrl teacher --ctrl-device cpu \
      --student $D/a$k.pt $COLLECT_EXTRA --ppo-sigma ckpt --ppo-record $dir/s$s.npz --grid-reward --map berlin --controller cpp_pp --threads 1 \
      > $dir/s$s.log 2>&1 &
  done
  wait
}
start=0; while [ -f $D/a$((start+1)).pt ]; do start=$((start+1)); done
for k in $(seq $start $((IT-1))); do
  t0=$(date +%s)
  collect $k $D/it$k
  if [ $k -eq 0 ] && [ ! -f $D/critic.pt ]; then
    python3 ppo_cleanrl.py --data "$D/it$k/*.npz" --actor $D/a0.pt --ref $D/a0.pt --critic $D/critic.pt --out $D/tmp.pt --critic-only true --cuda false "$@" > $D/ppo$k.warm.log 2>&1
  fi
  python3 ppo_cleanrl.py --data "$D/it$k/*.npz" --actor $D/a$k.pt --ref $D/a0.pt --critic $D/critic.pt --out $D/a$((k+1)).pt --cuda false "$@" > $D/ppo$k.log 2>&1
  echo "it $k $(head -2 $D/ppo$k.log | tr '\n' ' ') | $(grep -E 'early stop|explained' $D/ppo$k.log | tr '\n' ' ') | $(( $(date +%s)-t0 ))s" >> $D/progress.log
  if [ $(( (k+1) % 3 )) -eq 0 ]; then
    SEEDS="${EVAL_SEEDS:-7 42 100 2026 5 301 302 303 304 305 11 23}" EXTRA= rl_grid/evalstu.sh $D/a$((k+1)).pt ${N}_a$((k+1)) > $D/eval_a$((k+1)).log 2>&1; EXTRA="${EVAL_PERTURB:---stop-perturb 0.003}" rl_grid/evalstu.sh $D/a$((k+1)).pt ${N}_p$((k+1)) > /dev/null 2>&1
    echo "eval a$((k+1)): $(python3 rl_grid/evsum.py ${N}_a$((k+1))) // perturb: $(python3 rl_grid/evsum.py ${N}_p$((k+1)))" >> $D/progress.log
  fi
done
