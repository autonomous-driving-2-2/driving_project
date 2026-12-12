#!/bin/bash
# GT 없는 측위 overlay 만들기 (race_stack 원본은 그대로 두고 복사본에 패치·빌드).
#   bash tools/setup_gtfree_overlay.sh [OVERLAY=~/gtfree_ws] [RACE_STACK=~/forza_ws/race_stack]
# 들어가는 것: localization/pf_localization.patch (#12/#14_lab_run: 파티클 필터 스캔 정합 + drive_model_odom 속도 추정,
#   EKF odom0 = /drive_model/odom) + tools/ekf_imu_topic.patch (EKF IMU 토픽 인자, 노이즈 시험용).
# 그다음 run_sim.sh 가 이 overlay 를 race_stack 위에 올려 띄운다 (pose_source:=pf odom_source:=model).
set -e
W=$(cd "$(dirname "$0")/.." && pwd)
OVERLAY=${OVERLAY:-$HOME/gtfree_ws}; RACE_STACK=${RACE_STACK:-$W/race_stack}
[ -e "$OVERLAY/src" ] && { echo "$OVERLAY/src 가 이미 있습니다. 지우고 다시 하려면: rm -rf $OVERLAY"; exit 1; }
python3 -c "import scipy" 2>/dev/null || { echo "python3-scipy 가 필요합니다: sudo apt install -y python3-scipy"; exit 1; }
mkdir -p "$OVERLAY/src/utilities/nodes"
cp -a "$RACE_STACK/particle_filter" "$RACE_STACK/state_estimation" "$RACE_STACK/stack_master" "$OVERLAY/src/"
cp -a "$RACE_STACK/utilities/nodes/frenet_odom_republisher" "$OVERLAY/src/utilities/nodes/"
patch -s -p1 -d "$OVERLAY/src" < "$W/localization/pf_localization.patch"
patch -s -p1 -d "$OVERLAY/src" < "$W/tools/ekf_imu_topic.patch"
ln -sfn "$RACE_STACK/stack_master" "$OVERLAY/stack_master"     # 지도 경로 (maps_root = prefix/../../stack_master/maps)
source /opt/ros/humble/setup.bash; source "$RACE_STACK/install/setup.bash"
cd "$OVERLAY" && colcon build --base-paths src --packages-select particle_filter frenet_odom_republisher state_estimation stack_master
echo "완료: $OVERLAY  (확인: source $OVERLAY/install/setup.bash; ros2 pkg prefix state_estimation)"
