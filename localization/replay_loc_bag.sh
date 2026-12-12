#!/bin/bash
# Offline localization A/B test: replay a bag from record_loc_bag.sh through the map server,
# (optionally noisy) EKF, particle filter and frenet_odom_republisher, and score the
# republished /car_state/pose with pose_error_recorder.py. Every configuration sees exactly
# the same drive, and noise_relay.py uses a fixed seed, so runs are directly comparable.
#
# Usage: replay_loc_bag.sh <bag_dir> <outdir> [noise=none|low|mid|high] [noise_seed=0]
#   PF_ARGS="-p sensor_model:=synpf ..."   particle filter parameter overrides
#   REP_ARGS="-p forward_predict:=false"   frenet_odom_republisher parameter overrides
#   EKF_YAML=<file>                        EKF parameters instead of state_estimation/config/ekf_sim.yaml
#   EKF speed comes from state_estimation drive_model_odom (drive command, needs /drive in the bag,
#   see record_loc_bag.sh) like in a race run. ODOM_SRC=gt uses /car_state/odom_GT instead (comparison).
#   MODEL_ARGS="-p deadband:=0.5"          drive_model_odom parameter overrides
#   EKF velocity vs simulator velocity is always written to velocity.txt (velocity_error.py).
#   OBST=5 [OBST_SEED=0]                    add 5 unmapped obstacles to the scan (scan_obstacle_relay.py)
#   KIDNAP="40 80 120" [KIDNAP_SHIFT=6] [KIDNAP_DYAW=0]      wrong /initialpose at those bag times (kidnap_test.py);
#                                           /pf/see_through is logged to health.csv. The watchdog is
#                                           off by default: add PF_ARGS="-p relocalize:=true".
#                                           In replay the car is not really moved, so drive_model_odom
#                                           keeps its speed (reset_on_initialpose:=false).
#   GLITCH=4 [GLITCH_SEED=0]               add 12-25 cm forward odometry jumps every ~4 s to the EKF output
#                                           the particle filter reads (odom_glitch_relay.py; laptop stalls)
# Note: the recorder's "age" is wall-clock based and meaningless in replay.
BAG=$(realpath "$1"); OUT=$(realpath -m "$2"); NOISE=${3:-none}; NSEED=${4:-0}
HERE=$(cd "$(dirname "$0")" && pwd)
RS=${RACE_STACK:-$HOME/forza_ws/race_stack}
mkdir -p "$OUT"
source /opt/ros/humble/setup.bash
source "$RS/install/setup.bash"
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-91} ROS_LOCALHOST_ONLY=1
MAPS="$RS/stack_master/maps"
pids=()
start() { setsid bash -c "$1" > "$OUT/$2.log" 2>&1 & pids+=($!); }

start "ros2 launch particle_filter localize_launch.py map_path:=$MAPS/berlin map_name:=berlin" loc
sleep 6
[ -n "$GLITCH" ] && PF_ARGS="$PF_ARGS -p odometry_topic:=/glitch/odom"
if [ -n "$PF_ARGS" ]; then
  pkill -x particle_filter; sleep 1
  start "ros2 run particle_filter particle_filter --ros-args -r __node:=particle_filter --params-file $(ros2 pkg prefix --share particle_filter)/config/localize.yaml $PF_ARGS" pf
fi
EKF_YAML=${EKF_YAML:-"$(ros2 pkg prefix --share state_estimation)/config/ekf_sim.yaml"}
ODOM0=/drive_model/odom
if [ "$ODOM_SRC" = gt ]; then ODOM0=/car_state/odom_GT; [ "$NOISE" != "none" ] && ODOM0=/noisy/odom; fi
IMU0=/vesc/sensors/imu/raw; [ "$NOISE" != "none" ] && IMU0=/noisy/imu
sed -e "s|^\( *odom0:\).*|\1 $ODOM0|" -e "s|^\( *imu0:\).*|\1 $IMU0|" "$EKF_YAML" > "$OUT/ekf.yaml"
[ "$NOISE" != "none" ] && start "python3 $HERE/noise_relay.py --level $NOISE --seed $NSEED" noise
start "ros2 run robot_localization ekf_node --ros-args -r __node:=ekf_filter_node --params-file $OUT/ekf.yaml -p use_sim_time:=true -r /odometry/filtered:=/early_fusion/odom" ekf
[ "$ODOM_SRC" != gt ] && start "ros2 run state_estimation drive_model_odom --ros-args -p vehicle_params:=$RS/stack_master/config/SIM/sim_params.yaml ${KIDNAP:+-p reset_on_initialpose:=false} $MODEL_ARGS" model
[ -n "$GLITCH" ] && start "python3 $HERE/odom_glitch_relay.py --period $GLITCH --seed ${GLITCH_SEED:-0}" glitch
start "ros2 run frenet_odom_republisher frenet_odom_republisher_node --ros-args -p use_sim_time:=true -p pose_topic:=/pf/viz/inferred_pose $REP_ARGS" rep
PLAY_ARGS=""
if [ -n "$OBST" ] && [ "$OBST" -gt 0 ]; then
  start "python3 $HERE/scan_obstacle_relay.py --num $OBST --seed ${OBST_SEED:-0}" obst
  PLAY_ARGS="--remap /scan:=/scan_raw"
fi
sleep 10
DUR=$(ros2 bag info "$BAG" | awk '/Duration/{gsub("s","",$2); print int($2)+1}')
start "python3 $HERE/pose_error_recorder.py --out '$OUT/pose_error.csv' --duration $((DUR+8))" rec
start "python3 $HERE/velocity_error.py --out '$OUT/velocity.txt' --duration $((DUR+8))" vel
start "python3 $HERE/kidnap_test.py --out '$OUT/health.csv' --shift ${KIDNAP_SHIFT:-6} --dyaw ${KIDNAP_DYAW:-0} --at $KIDNAP" kid
sleep 2
ros2 bag play "$BAG" --clock $PLAY_ARGS > "$OUT/play.log" 2>&1
sleep 8
for ((i=${#pids[@]}-1;i>=0;i--)); do kill -INT -- -${pids[$i]} 2>/dev/null; sleep 1; done
sleep 3
for p in "${pids[@]}"; do kill -KILL -- -$p 2>/dev/null; done
for name in particle_filter ekf_node frenet_odom_republisher_node map_server lifecycle_manager; do
  pkill -KILL -x "${name:0:15}" 2>/dev/null  # comm names are cut at 15 chars
done
tail -n 2 "$OUT/rec.log"
