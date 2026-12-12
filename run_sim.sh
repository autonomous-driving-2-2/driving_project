#!/bin/bash
# 시뮬레이터 + 장애물 + 상태 머신 + MPPI 플래너 + 컨트롤러를 한 번에 띄운다. Ctrl+C 로 전부 종료.
# 처음 한 번: bash tools/setup_gtfree_overlay.sh  (GT 없는 측위 overlay, ~/gtfree_ws)
#   bash run_sim.sh                       # berlin, seed 2026, student = share_student/student_rl_g7_a15.pt (#14 PPO), 플래너 = configs/drive.yaml + checkpoint.pt
#   CTRL=pp bash run_sim.sh               # 컨트롤러를 C++ PP 로
#   MAP=hyhall12 SEED=7 bash run_sim.sh
#   PLANNER_SET="planner.gap_fill.width=0" bash run_sim.sh   # 틈 메우기 끔
#   CKPT=~/forza_ws/mppi_base_planner/runs/hp2_ft/ckpt_004000.pt bash run_sim.sh   # 다른 플래너 체크포인트
#   STUDENT=~/forza_ws/controller/learned/models/student_pr11b_a18.pt bash run_sim.sh   # 이전 student (DAgger)
#   STU_ARGS="--restart-speed 0" bash run_sim.sh   # student 정지 재출발 규칙 끔
#   PLANNER_HZ=40 bash run_sim.sh         # 플래너 주기 40 Hz (기본 0 = 학습 주기 20 Hz)
#   IMU_NOISE=mid bash run_sim.sh         # IMU yaw rate 에 노이즈 (low|mid|high, tools/imu_noise_relay.py) → EKF·student 가 /noisy/imu 사용
#   GT=1 bash run_sim.sh                  # 비교용: 주행에 GT 위치·속도 사용 (레이스 금지)
# 기본 (GT=0): 주행 중 Ground Truth 미사용. ~/gtfree_ws overlay (localization/pf_localization.patch 를
#   race_stack 원본 대신 복사본에 적용·빌드, tools/setup_gtfree_overlay.sh) 를 올려 위치 = 파티클 필터, 속도 = 구동 명령 + IMU + PF 로 추정 (EKF odom0 = /drive_model/odom).
W=$(cd "$(dirname "$0")" && pwd)
MAP=${MAP:-berlin}; SEED=${SEED:-2026}; NOBS=${NOBS:-5}; CTRL=${CTRL:-student}
STUDENT=${STUDENT:-$W/share_student/student_rl_g7_a15.pt}
PLANNER_SET=${PLANNER_SET:-}
STU_ARGS=${STU_ARGS:-}
PLANNER_HZ=${PLANNER_HZ:-0}
IMU_NOISE=${IMU_NOISE:-}; IMU_SEED=${IMU_SEED:-0}
GT=${GT:-0}; OVERLAY=${OVERLAY:-$HOME/gtfree_ws}
LOG=${LOG:-/tmp/forza_sim_logs}; mkdir -p "$LOG"

# 이전에 띄운 스택이 남아 있으면 끄고, 강제 종료로 남은 DDS 공유메모리 파일을 지운다
# (안 지우면 "RTPS_TRANSPORT_SHM Error ... open_and_lock_file failed" 가 뜸)
# 끌 대상: 이전 run_sim.sh (pid 파일) + 실행 파일 경로가 ROS 노드인 프로세스만 (명령줄에 글자만 들어간 셸·편집기는 제외)
PIDF="$LOG/run_sim.pid"
if [ -f "$PIDF" ]; then op=$(cat "$PIDF"); [ "$op" != "$$" ] && grep -q run_sim /proc/$op/cmdline 2>/dev/null && kill -INT "$op" 2>/dev/null && sleep 3; fi
echo $$ > "$PIDF"
ros_pids() { ps -eo pid=,args= | awk -v me=$$ '$1 != me && ($2 ~ /^\/opt\/ros\/humble\/lib\// || $2 ~ /\/(race_stack|gtfree_ws)\/install\// \
  || (($2 ~ /python3$/) && ($3 ~ /^\/opt\/ros\/humble\/bin\/ros2$/ || $3 ~ /\/(race_stack|gtfree_ws)\/install\// || $3 ~ /^(ros_node|student_node)\.py$/ || $3 ~ /imu_noise_relay\.py$/))) {print $1}'; }
if [ -n "$(ros_pids)" ]; then
  echo "[0] 남아 있던 ROS 프로세스 종료"; kill -INT $(ros_pids) 2>/dev/null; sleep 4
  [ -n "$(ros_pids)" ] && kill -9 $(ros_pids) 2>/dev/null; sleep 1
fi
rm -f /dev/shm/fastrtps_* /dev/shm/sem.fastrtps_* 2>/dev/null

source /opt/ros/humble/setup.bash
source "$W/race_stack/install/setup.bash"
if [ "$GT" = 1 ]; then
  SIM_ARGS="pose_source:=gt"; echo "[주의] GT 모드: 위치 = /car_state/pose_GT, 속도 = odom_GT (비교용)"
else
  [ -f "$OVERLAY/install/setup.bash" ] || { echo "GT 없는 측위 overlay 가 없습니다: $OVERLAY  →  bash $W/tools/setup_gtfree_overlay.sh"; exit 1; }
  source "$OVERLAY/install/setup.bash"
  SIM_ARGS="pose_source:=pf odom_source:=model"; echo "GT 미사용: 위치 = 파티클 필터, 속도 = /drive_model/odom (EKF)"
fi

trap 'echo; echo "종료 중..."; kill 0' INT TERM EXIT

if [ -n "$IMU_NOISE" ]; then
  echo "[0] IMU yaw rate 노이즈 ($IMU_NOISE) → /noisy/imu"
  python3 "$W/tools/imu_noise_relay.py" --level $IMU_NOISE --seed $IMU_SEED > "$LOG/imu_noise.log" 2>&1 &
  SIM_ARGS="$SIM_ARGS imu_topic:=/noisy/imu"; STU_ARGS="$STU_ARGS --imu-topic /noisy/imu"
fi

echo "[1] 시뮬레이터 ($MAP)";  ros2 launch stack_master base_system_launch.xml map_name:=$MAP $SIM_ARGS > "$LOG/sim.log" 2>&1 &
sleep 6
echo "[2] 장애물 (seed $SEED, $NOBS 개)"; ros2 launch race_manager race_manager_launch.xml map_name:=$MAP seed:=$SEED num_obstacles:=$NOBS plot:=true > "$LOG/race_manager.log" 2>&1 &
echo "[3] 상태 머신"
ros2 run state_machine state_machine --ros-args -r __node:=state_machine \
  --params-file "$(ros2 pkg prefix --share stack_master)/config/state_machine_params.yaml" \
  -p mode:=timetrials -r /local_waypoints:=/state_machine/local_waypoints > "$LOG/state_machine.log" 2>&1 &
sleep 2
echo "[4] MPPI 플래너"
(cd "$W/mppi_base_planner" && exec python3 ros_node.py --map $MAP --samples 0 --rate $PLANNER_HZ ${CKPT:+--checkpoint $CKPT} ${PLANNER_SET:+--set $PLANNER_SET}) > "$LOG/planner.log" 2>&1 &
if [ "$CTRL" = pp ]; then
  echo "[5] C++ PP"; ros2 launch controller_cpp controller_launch.xml mode:=PP racecar_version:=NUC2 LU_table:=SIM_linear > "$LOG/controller.log" 2>&1 &
else
  echo "[5] student ($STUDENT)"
  (cd "$W/controller/learned" && exec python3 student_node.py --imu-mode vr --record '' --checkpoint "$STUDENT" $STU_ARGS) > "$LOG/controller.log" 2>&1 &
fi
echo "로그: $LOG/{sim,race_manager,state_machine,planner,controller}.log   (Ctrl+C 로 전부 종료)"
tail -n +1 -F "$LOG/planner.log" "$LOG/controller.log"
