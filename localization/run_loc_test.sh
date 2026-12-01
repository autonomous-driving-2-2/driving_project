#!/bin/bash
# Localization test on Berlin: the car drives on the PF pose (pose_source:=pf) with the
# stock state machine + C++ Pure Pursuit, while pose_error_recorder.py scores the pose
# against ground truth offline. Optional odometry/IMU noise via noise_relay.py.
#
# Usage: run_loc_test.sh <outdir> [duration_s=90] [noise=none|low|mid|high] [num_obstacles=0] [seed=2026]
# PF_ARGS="-p beam_layout:=boxed -p sensor_model:=synpf" restarts the particle filter with
# parameter overrides on top of its localize.yaml (for A/B tests without editing configs).
# Output: <outdir>/rec.log (summary), pose_error.csv, and the node logs.
# CPU pinning keeps the simulator responsive on 8-core laptops; RViz is closed.
OUT=$(realpath -m "$1"); DUR=${2:-90}; NOISE=${3:-none}; N=${4:-0}; SEED=${5:-2026}
HERE=$(cd "$(dirname "$0")" && pwd)
RS=${RACE_STACK:-$HOME/forza_ws/race_stack}
mkdir -p "$OUT"
source /opt/ros/humble/setup.bash
source "$RS/install/setup.bash"
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-89} ROS_LOCALHOST_ONLY=1
pids=()
start() { setsid taskset -c "$1" bash -c "$2" > "$OUT/$3.log" 2>&1 & pids+=($!); }

start 0-3 "ros2 launch stack_master base_system_launch.xml map_name:=berlin pose_source:=pf" sim
sleep 15
pkill -x rviz2
if [ "$NOISE" != "none" ]; then
  # Swap the stock EKF for one that reads the noisy topics.
  sed -e 's|odom0: /car_state/odom_GT|odom0: /noisy/odom|' -e 's|imu0: /vesc/sensors/imu/raw|imu0: /noisy/imu|' \
    "$(ros2 pkg prefix --share state_estimation)/config/ekf_sim.yaml" > "$OUT/ekf_noisy.yaml"
  pkill -x ekf_node; sleep 1
  start 0-3 "python3 $HERE/noise_relay.py --level $NOISE --seed $SEED" noise
  start 0-3 "ros2 run robot_localization ekf_node --ros-args -r __node:=ekf_filter_node --params-file $OUT/ekf_noisy.yaml -r /odometry/filtered:=/early_fusion/odom" ekf
  sleep 2
fi
if [ -n "$PF_ARGS" ]; then
  pkill -x particle_filter; sleep 1
  start 0-3 "ros2 run particle_filter particle_filter --ros-args -r __node:=particle_filter --params-file $(ros2 pkg prefix --share particle_filter)/config/localize.yaml $PF_ARGS" pf
  sleep 8
fi
if [ "$N" -gt 0 ]; then
  start 0-3 "cd '$OUT' && ros2 launch race_manager race_manager_launch.xml map_name:=berlin seed:=$SEED num_obstacles:=$N plot:=false" rm
  sleep 6
fi
start 4-5 "ros2 run state_machine state_machine --ros-args -r __node:=state_machine --params-file \$(ros2 pkg prefix --share stack_master)/config/state_machine_params.yaml -p mode:=timetrials" sm
sleep 4
start 6-7 "python3 $HERE/pose_error_recorder.py --out '$OUT/pose_error.csv' --duration $((DUR+5))" rec
start 4-5 "ros2 launch controller_cpp controller_launch.xml mode:=PP racecar_version:=NUC2 LU_table:=SIM_linear" ctrl
sleep "$DUR"; sleep 10
for ((i=${#pids[@]}-1;i>=0;i--)); do kill -INT -- -${pids[$i]} 2>/dev/null; sleep 2; done
sleep 3
for p in "${pids[@]}"; do kill -KILL -- -$p 2>/dev/null; done
# Launch children that outlive their group (exact process names only).
for name in gym_bridge particle_filter ekf_node frenet_odom_republisher_node global_parameter_node \
            global_trajectory_publisher map_server robot_state_publisher lifecycle_manager \
            state_machine controller_manager_cpp obstacle_spawner scorer speed_scaler; do
  pkill -KILL -x "${name:0:15}" 2>/dev/null  # comm names are cut at 15 chars
done
tail -n 2 "$OUT/rec.log"
