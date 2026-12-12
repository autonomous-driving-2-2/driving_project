#!/bin/bash
# GT 없는 측위 overlay 만들기 (race_stack 원본은 그대로 두고 복사본에 패치·빌드).
#   bash tools/setup_gtfree_overlay.sh [OVERLAY=~/gtfree_ws] [RACE_STACK=~/forza_ws/race_stack]
# 들어가는 것: localization/pf_localization.patch (#12/#14_lab_run: 파티클 필터 스캔 정합 + drive_model_odom 속도 추정,
#   EKF odom0 = /drive_model/odom) + tools/ekf_imu_topic.patch (EKF IMU 토픽 인자, 노이즈 시험용).
# 그다음 run_sim.sh 가 이 overlay 를 race_stack 위에 올려 띄운다 (pose_source:=pf odom_source:=model).
# 지도: maps/ 의 지도 (berlin) 중 race_stack/stack_master/maps 에 없는 것만 폴더째 추가 (race_stack 기존 파일은 그대로).
# 다시 실행해도 됨: 이미 있는 지도·overlay 는 건너뜀.
set -e
W=$(cd "$(dirname "$0")/.." && pwd)
OVERLAY=${OVERLAY:-$HOME/gtfree_ws}; RACE_STACK=${RACE_STACK:-$W/race_stack}
for m in "$W"/maps/*/; do
  n=$(basename "$m")
  if [ -e "$RACE_STACK/stack_master/maps/$n" ]; then echo "지도 $n: 이미 있음"
  else cp -a "$m" "$RACE_STACK/stack_master/maps/$n"; echo "지도 $n: 추가 ($RACE_STACK/stack_master/maps/$n)"; fi
done
if [ -e "$OVERLAY/src" ]; then
  # overlay 의 stack_master 복사본이 race_stack 설정 (config/, 예: SIM/sim.yaml 출발 자세) 을 가리므로
  # race_stack 쪽 설정이 바뀌었으면 복사본도 맞추고 다시 빌드 (패치는 launch/ 만 바꿔서 config/ 는 그대로 복사해도 됨)
  if diff -rq "$RACE_STACK/stack_master/config" "$OVERLAY/src/stack_master/config" >/dev/null; then
    echo "GT 없는 측위 overlay: 이미 있음 ($OVERLAY). 새로 만들려면 rm -rf $OVERLAY 후 다시 실행"
  else
    echo "GT 없는 측위 overlay: race_stack 의 stack_master/config 가 바뀌어 복사본을 맞추고 다시 빌드"
    rm -rf "$OVERLAY/src/stack_master/config"; cp -a "$RACE_STACK/stack_master/config" "$OVERLAY/src/stack_master/config"
    set +u; source /opt/ros/humble/setup.bash; source "$RACE_STACK/install/setup.bash"
    (cd "$OVERLAY" && colcon build --base-paths src --packages-select stack_master)
  fi
  exit 0
fi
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
