#!/bin/bash
# Evaluation-format runs of the candidate controllers on the GT-free localization, then a table.
# Run lab/setup_lab.sh once first.
#
#   lab/run_lab.sh [outdir=lab/results/<date_time>] [ctrls="pp learned"] [obs="1 3 5"] [seeds="2026"] [dur=180]
#
#   pp      : MPPI planner + C++ MPPI controller   (.lab/pp,      README of #11_pp_tracking_mppi_safety)
#   learned : MPPI planner + learned student      (.lab/learned, share_student/RUN.md of #13)
# Both drive on base_system pose_source:=pf odom_source:=model (no ground truth). The controllers
# alternate per (obstacles, seed) so a PC that slows down over time hits both alike.
# Each run checks which nodes subscribe to the GT topics (gt_check.txt; only race_manager may).
#   STUDENT=student_pr10b_a30.pt  other learned checkpoint (in share_student/)
#   LAPTOP=1  pins node groups to cores and closes RViz (8-core laptops; leave unset in the lab)
#   NOVIZ=1   closes RViz on any PC
#   LAT=1     also runs lab/latency_probe.py: topic rates and sensor-to-command latency (latency.json)
#   RESET=100 endurance mode: lab/collision_reset.py puts the car back on the start pose after a
#             collision or a 10 s stop and announces when 100 laps are done; set dur long enough
#             (about 9 s a lap). The table then counts all laps and collisions of the run.
FW=$(cd "$(dirname "$0")/.." && pwd); RS="$FW/race_stack"; LAB="$FW/.lab"
OUT=$(realpath -m "${1:-$FW/lab/results/$(date +%m%d_%H%M)}")
CTRLS=${2:-"pp learned"}; OBS=${3:-"1 3 5"}; SEEDS=${4:-"2026"}; DUR=${5:-180}
STUDENT=${STUDENT:-student_pr11b_a18.pt}
for c in $CTRLS; do [ -d "$LAB/$c" ] || { echo "no $LAB/$c: run lab/setup_lab.sh first"; exit 1; }; done
mkdir -p "$OUT"
set +u; source /opt/ros/humble/setup.bash; source "$RS/install/setup.bash"
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-89} ROS_LOCALHOST_ONLY=1
if [ -n "$LAPTOP" ]; then export OMP_WAIT_POLICY=PASSIVE; C_SIM=0-2; C_PLN=3-4; C_CTL=5-7; CTL_ENV="OMP_THREAD_LIMIT=3"
else C_SIM=0-$(($(nproc)-1)); C_PLN=$C_SIM; C_CTL=$C_SIM; CTL_ENV=""; fi

cleanup() {
  for p in "${pids[@]}"; do kill -INT -- -$p 2>/dev/null; done; sleep 4
  for p in "${pids[@]}"; do kill -KILL -- -$p 2>/dev/null; done
  for name in gym_bridge particle_filter ekf_node frenet_odom_republisher_node global_parameter_node \
              global_trajectory_publisher map_server robot_state_publisher lifecycle_manager \
              obstacle_spawner scorer speed_scaler mppi_controller_node rviz2 drive_model_odom; do
    pkill -KILL -x "${name:0:15}" 2>/dev/null
  done
  pkill -KILL -f "$LAB/.*/mppi_planner/(ros_node|student_node).py" 2>/dev/null
  pkill -INT -f "$FW/lab/collision_reset.py|$FW/lab/latency_probe.py" 2>/dev/null
  sleep 2
}
trap 'cleanup; exit 130' INT TERM

# Who subscribes to the ground-truth topics. Only the race_manager referee may.
gt_check() {
  for t in /car_state/odom_GT /car_state/pose_GT; do
    echo "## $t"; ros2 topic info -v "$t" 2>/dev/null
  done > "$RUN/gt_topics.txt"
  python3 - "$RUN/gt_topics.txt" > "$RUN/gt_check.txt" <<'PY'
import sys
topic, bad, node = None, [], None
for line in open(sys.argv[1]):
    line = line.strip()
    if line.startswith('## '): topic = line[3:]
    elif line.startswith('Node name:'): node = line.split(':', 1)[1].strip()
    elif line.startswith('Endpoint type:') and 'SUBSCRIPTION' in line:
        if node not in ('scorer', 'obstacle_spawner', 'report'): bad.append(f'{topic}<-{node}')
print('GT_USED ' + ' '.join(bad) if bad else 'GT_FREE')
PY
  echo "   $(cat "$RUN/gt_check.txt")"
}

for N in $OBS; do for SEED in $SEEDS; do for C in $CTRLS; do
  RUN="$OUT/${C}_obs${N}_seed${SEED}"; mkdir -p "$RUN"; pids=()
  start() { setsid taskset -c "$1" bash -c "$2" > "$RUN/$3.log" 2>&1 & pids+=($!); }
  echo "== $C obs=$N seed=$SEED ($(date +%H:%M:%S))"
  start $C_SIM "ros2 launch stack_master base_system_launch.xml map_name:=berlin pose_source:=pf odom_source:=model" sim
  sleep 15
  { [ -n "$NOVIZ" ] || [ -n "$LAPTOP" ]; } && pkill -x rviz2
  start $C_SIM "cd '$RUN' && ros2 launch race_manager race_manager_launch.xml map_name:=berlin seed:=$SEED num_obstacles:=$N plot:=false" rm
  sleep 8
  if [ "$C" = pp ]; then
    # controller first: it must have the raceline before the first planner path arrives
    start $C_CTL "$CTL_ENV ros2 launch controller_cpp mppi_controller_launch.xml map_name:=berlin" ctrl
    timeout 20 bash -c "until grep -q 'Raceline loaded' '$RUN/ctrl.log'; do sleep 0.5; done" \
      || echo "   warning: controller did not report the raceline within 20 s"
    start $C_PLN "cd '$LAB/pp/mppi_planner' && python3 ros_node.py --cpp-pp --race-stack '$RS' --samples 0" planner
  else
    start $C_PLN "cd '$LAB/learned/mppi_planner' && python3 ros_node.py --cpp-pp --race-stack '$RS' \
      --checkpoint ../share_student/planner_t227.pt --config ../share_student/planner_config.yaml \
      --gap true --hold-bonus 200 --raceline-lat-w 6 --collision-w 20 --samples 0" planner
    sleep 5
    start $C_CTL "cd '$LAB/learned/mppi_planner' && python3 student_node.py \
      --checkpoint ../share_student/$STUDENT --imu-mode vr --record ''" ctrl
  fi
  [ -n "$RESET" ] && start $C_SIM "cd '$RUN' && python3 '$FW/lab/collision_reset.py' --laps $RESET" reset
  [ -n "$LAT" ] && start $C_PLN "cd '$RUN' && python3 '$FW/lab/latency_probe.py' --duration $((DUR-25)) --period 30" latency
  sleep 20; gt_check
  sleep $((DUR - 20))
  cleanup
done; done; done

python3 - "$OUT" "$RESET" <<'PY'
import glob, json, os, statistics, sys
out, endurance = sys.argv[1], len(sys.argv) > 2 and sys.argv[2] != ''
if endurance:
    print(f"\n{'run':28s} {'laps':>5s} {'best':>7s} {'median':>7s} {'collisions':>10s} {'stuck':>5s}  gt")
    for run in sorted(glob.glob(os.path.join(out, '*_obs*_seed*'))):
        name = os.path.basename(run)
        gtf = os.path.join(run, 'gt_check.txt')
        gt = open(gtf).read().strip() if os.path.exists(gtf) else '?'
        files = sorted(glob.glob(os.path.join(run, 'race_result', '*.json')))
        rs = os.path.join(run, 'collision_reset.json')
        stuck = json.load(open(rs))['stuck_resets'] if os.path.exists(rs) else '-'
        if not files:
            print(f'{name:28s} no result  {gt}'); continue
        d = json.load(open(files[-1]))
        clean = [l['time'] for l in d['laps'] if not l['total'] and not l.get('partial')]
        best = f'{min(clean):.3f}' if clean else '-'
        med = f'{statistics.median(clean):.3f}' if clean else '-'
        print(f"{name:28s} {d['laps_completed']:5d} {best:>7s} {med:>7s} {d['collisions']['total']:10d} {stuck!s:>5s}  {gt}")
    print('laps = all completed laps; best/median over clean full laps (reset laps are void);\n'
          'collisions = scorer count; stuck = resets after a 10 s stop without a collision')
    sys.exit(0)
rows = []
print(f"\n{'run':28s} {'laps':>4s} {'clean_laps':>10s} {'best_lap':>9s} {'collisions':>10s}  gt")
for run in sorted(glob.glob(os.path.join(out, '*_obs*_seed*'))):
    name = os.path.basename(run)
    gt = open(os.path.join(run, 'gt_check.txt')).read().strip() if os.path.exists(os.path.join(run, 'gt_check.txt')) else '?'
    files = sorted(glob.glob(os.path.join(run, 'race_result', '*.json')))
    if not files:
        print(f'{name:28s} no result  {gt}'); continue
    d = json.load(open(files[-1]))
    d['laps'] = d['laps'][:10]          # a run ends after 10 laps
    clean = 0
    for lap in d['laps']:
        if lap['total']:
            break
        clean += 1
    counted = [l['time'] for l in d['laps'] if not l['total'] and not l.get('partial')]
    best = min(counted) if counted else None
    print(f"{name:28s} {d['laps_completed']:4d} {clean:10d} {best if best is not None else '-':>9} "
          f"{d['collisions']['total']:10d}  {gt}")
print('clean_laps = consecutive collision-free laps (max 10); best_lap = fastest clean full lap;\n'
      'gt = GT_FREE if no node but race_manager subscribed to /car_state/odom_GT or /car_state/pose_GT')
PY
echo "results: $OUT"
