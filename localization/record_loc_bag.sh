#!/bin/bash
# Record a sensor bag for offline localization A/B tests (replay_loc_bag.sh).
# The car is driven on the ground-truth pose by the stock state machine + C++ PP so that
# the data does not depend on the estimator under test. Ground truth is recorded only to
# score estimates offline; it never drives a race run.
#
# Usage: record_loc_bag.sh <bag_dir> [duration_s=150] [num_obstacles=0] [seed=2026]
BAG=$(realpath -m "$1"); DUR=${2:-150}; N=${3:-0}; SEED=${4:-2026}
RS=${RACE_STACK:-$HOME/forza_ws/race_stack}
LOG=$(dirname "$BAG")/$(basename "$BAG")_logs; mkdir -p "$LOG"
source /opt/ros/humble/setup.bash
source "$RS/install/setup.bash"
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-89} ROS_LOCALHOST_ONLY=1
pids=()
start() { setsid taskset -c "$1" bash -c "$2" > "$LOG/$3.log" 2>&1 & pids+=($!); }
start 0-3 "ros2 launch stack_master base_system_launch.xml map_name:=berlin pose_source:=gt" sim
sleep 15
pkill -x rviz2
if [ "$N" -gt 0 ]; then
  start 0-3 "cd '$LOG' && ros2 launch race_manager race_manager_launch.xml map_name:=berlin seed:=$SEED num_obstacles:=$N plot:=false" rm
  sleep 6
fi
start 4-5 "ros2 run state_machine state_machine --ros-args -r __node:=state_machine --params-file \$(ros2 pkg prefix --share stack_master)/config/state_machine_params.yaml -p mode:=timetrials" sm
sleep 4
start 6-7 "ros2 bag record -o '$BAG' /scan /car_state/odom_GT /vesc/sensors/imu/raw /car_state/pose_GT /global_waypoints /drive" bag
sleep 2
start 4-5 "ros2 launch controller_cpp controller_launch.xml mode:=PP racecar_version:=NUC2 LU_table:=SIM_linear" ctrl
sleep "$DUR"
for ((i=${#pids[@]}-1;i>=0;i--)); do kill -INT -- -${pids[$i]} 2>/dev/null; sleep 2; done
sleep 3
for p in "${pids[@]}"; do kill -KILL -- -$p 2>/dev/null; done
for name in gym_bridge particle_filter ekf_node frenet_odom_republisher_node global_parameter_node \
            global_trajectory_publisher map_server robot_state_publisher lifecycle_manager \
            state_machine controller_manager_cpp obstacle_spawner scorer speed_scaler; do
  pkill -KILL -x "${name:0:15}" 2>/dev/null  # comm names are cut at 15 chars
done
ros2 bag info "$BAG" | grep -E 'Duration|Count|Topic' | head -8
