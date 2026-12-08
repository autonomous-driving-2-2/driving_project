# 학습 컨트롤러(student) 실행 방법

C++ PP 대신 학습된 컨트롤러가 MPPI 플래너 경로를 따라가며 `/drive`를 냅니다.

## 파일

| 파일 | 내용 |
|---|---|
| `student_pr11b_a18.pt` | 컨트롤러 (최신). 경로 11점, 속도(vx) 노이즈 넣고 학습 |
| `student_pr10b_a30.pt` | 컨트롤러 (이전 최고). 경로 31점 |
| `planner_t227.pt` | MPPI 플래너 체크포인트 (컨트롤러 학습 때 쓴 것과 같음) |
| `planner_config.yaml` | MPPI 플래너 설정 |

## 준비

1. `forza_ws`를 `#13_learned_controller` 브랜치로 받습니다. `mppi_planner/student_node.py`, `student_ctrl.py`가 필요합니다.
2. `race_stack`에 `#10_pf_localization` 브랜치의 측위 패치(`patches/pf_localization.patch`)를 적용·빌드합니다. 방법은 #10 README와 같습니다.
3. 이 폴더(`share_student`)를 `forza_ws` 바로 아래에 둡니다 (`~/forza_ws/share_student`). 아래 명령은 `mppi_planner`에서 `../share_student/`로 파일을 찾습니다.
4. 코드에 `/home/misys/forza_ws` 경로가 들어 있습니다. 위치가 다르면 `planner_config.yaml`의 `race_stack` 경로를 고치세요.

## 실행 (터미널 4개)

각 터미널에서 먼저:

```bash
source /opt/ros/humble/setup.bash
source ~/forza_ws/race_stack/install/setup.bash
export ROS_DOMAIN_ID=89 ROS_LOCALHOST_ONLY=1
```

```bash
# 터미널 1 · 시뮬레이터 + 측위 (PF)
ros2 launch stack_master base_system_launch.xml map_name:=berlin pose_source:=pf

# 터미널 2 · 장애물과 랩 기록 (터미널 1이 뜬 뒤)
ros2 launch race_manager race_manager_launch.xml map_name:=berlin seed:=2026 num_obstacles:=5 plot:=true

# 터미널 3 · MPPI 플래너
cd ~/forza_ws/mppi_planner
python3 ros_node.py --cpp-pp --checkpoint ../share_student/planner_t227.pt --config ../share_student/planner_config.yaml \
  --gap true --hold-bonus 200 --raceline-lat-w 6 --collision-w 20 --samples 0

# 터미널 4 · 학습 컨트롤러 (플래너가 뜬 뒤)
cd ~/forza_ws/mppi_planner
python3 student_node.py --checkpoint ../share_student/student_pr11b_a18.pt --imu-mode vr --record ''
```

- 이전 모델을 돌리려면 터미널 4의 `--checkpoint`만 `student_pr10b_a30.pt`로 바꿉니다. 경로 점 수(11/31)는 체크포인트에서 자동으로 읽습니다.
- `--imu-mode vr`: 횡가속도 입력을 `/car_state/odom` 속도 × IMU yaw rate로 계산합니다(학습 때와 같은 방식).
- C++ PP 컨트롤러나 다른 `/drive` 발행 노드를 같이 띄우지 마세요.
- GT 위치와 비교하려면 터미널 1에서 `pose_source:=gt`.
- 정지: 터미널 4 → 3 → 2 → 1 순서로 Ctrl+C. 랩 기록은 터미널 2를 실행한 폴더의 `race_result/`에 저장됩니다.

## 알려진 약점

s≈22~24 m 헤어핀 안쪽에 장애물이 바짝 붙은 배치에서 장애물 앞에 멈출 수 있습니다. 플래너 경로 자체가 막히는 경우라 teacher(제어 MPPI)도 같은 배치에서 멈춥니다.

## #14 RL fine-tuning with the grid-map reward

- `student_rl_g3_a12.pt` (recommended): PPO from `student_pr11b_a18.pt`. The input is still the #13 planner path, lidar and IMU.
  - Grid reward: tracking error to the planner path (only where the path is grid-safe), plus a body-margin penalty (`mppi_base_planner/grid_reward.py`).
  - Random forced-brake perturbation (`--stop-perturb 0.003`) and a standstill penalty (`--w-stop 0.1`).
- `student_rl_g2_a12.pt`: same without the standstill penalty.
- Python sim, 12 seeds x 10 laps, 5 obstacles:

  | model | clean lap | failures (obstacle/wall/stuck) |
  |---|---|---|
  | a18 | 8.43 s | 18 (9/6/3) |
  | g2_a12 | 8.01 s | 6 (3/0/3) |
  | g3_a12 | 7.96 s | 8 (3/4/1) |

- Known issue: the seed 2026 lap-5 chicane (two obstacles close together) still fails about 1 in 3 ROS runs. At that chicane the planner paths come within 0-10 cm of the obstacles, which is under the car half-width.
- Run from `mppi_base_planner`:
  ```
  INIT=<start ckpt> COLLECT_EXTRA="--stop-perturb 0.003" rl_grid/rl_loop.sh NAME ITERS --w-trk 2.0 --w-marg 30.0 --marg0 0.2 --bc-coef 0.3 --w-stop 0.1
  ```

### g4 (hard-seed replay + timing/friction randomisation): no clear gain

- `rl_grid/rl_loop2.sh`, starting from `student_rl_g3_a12.pt`.
  - Failed seeds from the previous collection are replayed (up to 8).
  - Per seed: latency 25/30/35 ms, act-delay 5-20 ms, jitter 0.3-0.6, mu 0.9-1.05.
  - Latency 50 ms broke almost every lap (23/24), so it was dropped.
- Evaluation, 24 seeds x 10 laps = 240 laps:

  | model | clean lap | failures (obstacle/wall/stuck) |
  |---|---|---|
  | g3_a12 | 7.97 s | 21 (11/8/2) |
  | g4_a12 | 8.03 s | 18 (16/1/1) |
  | g4_a15 | 7.98 s | 22 (17/4/1) |

- In ROS, g4_a12 still stalled once in two runs at the seed 2026 lap-5 chicane.
- `student_rl_g3_a12.pt` stays the recommended model. Training the controller alone has plateaued at about 20 failures per 240 laps.
