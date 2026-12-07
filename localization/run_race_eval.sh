#!/bin/bash
# Race-format evaluation of the full stack (#9 README procedure): Berlin, random obstacles,
# one run per (obstacles, seed), each run 180 s, then a table of best lap / lap count.
# Compares the localization pose against the ground-truth pose the old setup drove on.
#
# Usage: run_race_eval.sh <outdir> [pose=pf|gt] ["1 3 5"] ["2026 7 42"] [duration_s=180]
#   pose=pf : base_system pose_source:=pf, controller odom_topic:=/car_state/odom  (race setup)
#   pose=gt : base_system pose_source:=gt, controller odom_topic:=/car_state/odom_GT (reference only)
#   LAPTOP=1  pins node groups to cores, closes RViz and sets OMP_WAIT_POLICY=PASSIVE
#             (needed on 8-core laptops; leave unset on the lab PC).
#   VIZ=1     keeps RViz open (with LAPTOP=1). NOVIZ=1 closes RViz on any PC (RViz on/off comparison).
#   PF_ARGS="-p range_method:=glt"  restarts the particle filter with parameter overrides (A/B tests),
#             e.g. PF_ARGS="-p relocalize:=true" for the lost-pose watchdog.
#   NOISE=mid adds odometry/IMU noise for the EKF (noise_relay.py; none|low|mid|high), to rehearse
#             the evaluation's sensor noise. Test only.
#   The EKF speed comes from state_estimation drive_model_odom (drive command + speed model), so no
#   ground-truth topic is used while driving. ODOM_SRC=gt uses /car_state/odom_GT (comparison only).
#   REC=1     also runs pose_error_recorder.py (localization error vs GT, scored offline only).
# Lap count follows the evaluation rule: laps completed before the first collision (a
# collision stops the car for good). Best lap: fastest clean, fully timed lap.
OUT=$(realpath -m "$1"); POSE=${2:-pf}; OBS=${3:-"1 3 5"}; SEEDS=${4:-"2026"}; DUR=${5:-180}
FW=${FORZA_WS:-$HOME/forza_ws}; RS="$FW/race_stack"
mkdir -p "$OUT"
source /opt/ros/humble/setup.bash
source "$RS/install/setup.bash"
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-89} ROS_LOCALHOST_ONLY=1
if [ "$POSE" = gt ]; then ODOM=/car_state/odom_GT; else ODOM=/car_state/odom; fi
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
  pkill -KILL -f "$FW/mppi_planner/ros_node.py" 2>/dev/null
  pkill -INT -f "$FW/localization/pose_error_recorder.py" 2>/dev/null
  pkill -KILL -f "$FW/localization/noise_relay.py" 2>/dev/null
  sleep 2
}

for N in $OBS; do for SEED in $SEEDS; do
  RUN="$OUT/${POSE}_obs${N}_seed${SEED}"; mkdir -p "$RUN"; pids=()
  start() { setsid taskset -c "$1" bash -c "$2" > "$RUN/$3.log" 2>&1 & pids+=($!); }
  echo "== $POSE obs=$N seed=$SEED"
  start $C_SIM "ros2 launch stack_master base_system_launch.xml map_name:=berlin pose_source:=$POSE odom_source:=${ODOM_SRC:-model}" sim
  sleep 15
  { [ -n "$NOVIZ" ] || { [ -z "$VIZ" ] && [ -n "$LAPTOP" ]; }; } && pkill -x rviz2
  if [ -n "$NOISE" ] && [ "$NOISE" != none ]; then
    ODOM0=/drive_model/odom; [ "$ODOM_SRC" = gt ] && ODOM0=/noisy/odom
    sed -e "s|^\( *odom0:\).*|\1 $ODOM0|" -e 's|imu0: /vesc/sensors/imu/raw|imu0: /noisy/imu|' \
      "$(ros2 pkg prefix --share state_estimation)/config/ekf_sim.yaml" > "$RUN/ekf_noisy.yaml"
    pkill -x ekf_node; sleep 1
    start $C_SIM "python3 $FW/localization/noise_relay.py --level $NOISE --seed $SEED" noise
    start $C_SIM "ros2 run robot_localization ekf_node --ros-args -r __node:=ekf_filter_node --params-file $RUN/ekf_noisy.yaml -r /odometry/filtered:=/early_fusion/odom" ekf
    sleep 2
  fi
  if [ -n "$PF_ARGS" ]; then
    pkill -x particle_filter; sleep 1
    start $C_SIM "ros2 run particle_filter particle_filter --ros-args -r __node:=particle_filter --params-file \$(ros2 pkg prefix --share particle_filter)/config/localize.yaml $PF_ARGS" pf
    sleep 5
  fi
  start $C_SIM "cd '$RUN' && ros2 launch race_manager race_manager_launch.xml map_name:=berlin seed:=$SEED num_obstacles:=$N plot:=false" rm
  sleep 8
  # Controller before planner: it starts driving as soon as a planner path arrives, and if the
  # raceline (/global_waypoints, republished every 0.5 s) is not loaded by then it sets off on the
  # planner path, steering the other way, and can hit the wall at the start.
  start $C_CTL "$CTL_ENV ros2 launch controller_cpp mppi_controller_launch.xml map_name:=berlin odom_topic:=$ODOM log_period_ms:=${LOG_MS:-1000}" ctrl
  timeout 20 bash -c "until grep -q 'Raceline loaded' '$RUN/ctrl.log'; do sleep 0.5; done" \
    || echo "   warning: controller did not report the raceline within 20 s"
  start $C_PLN "python3 $FW/mppi_planner/ros_node.py --cpp-pp --race-stack $RS --samples 0" planner
  sleep 15
  [ -n "$REC" ] && start $C_PLN "python3 $FW/localization/pose_error_recorder.py --out '$RUN/pose_error.csv' --duration $((DUR-3))" rec
  sleep "$DUR"
  cleanup
done; done

python3 - "$OUT" "$POSE" <<'PY'
import glob, json, os, sys
out, pose = sys.argv[1], sys.argv[2]
print(f"\n{'run':28s} {'laps':>4s} {'clean_laps':>10s} {'best_lap':>9s} {'collisions':>10s} {'reloc':>5s}")
for run in sorted(glob.glob(os.path.join(out, f'{pose}_obs*'))):
    files = sorted(glob.glob(os.path.join(run, 'race_result', '*.json')))
    if not files:
        print(f'{os.path.basename(run):28s} no result'); continue
    d = json.load(open(files[-1]))
    # particle filter watchdog re-initializations (relocalize:=true), from the pf/sim node logs
    reloc = sum(open(f, errors='ignore').read().count('RELOCALIZED')
                for f in glob.glob(os.path.join(run, '*.log')))
    d['laps'] = d['laps'][:10]          # a run ends after 10 laps
    clean = 0
    for lap in d['laps']:
        if lap['total']:
            break
        clean += 1
    counted = [l['time'] for l in d['laps'] if not l['total'] and not l.get('partial')]
    best = min(counted) if counted else None
    print(f"{os.path.basename(run):28s} {d['laps_completed']:4d} {clean:10d} "
          f"{best if best is not None else '-':>9} {d['collisions']['total']:10d} {reloc:5d}")
print('lap count = consecutive collision-free laps (max 10); best lap = fastest clean full lap; '
      'reloc = particle filter re-initializations')
PY
