# driving_project

F1TENTH 자율주행 레이싱 작업 공간입니다. (ROS 2 Humble, F1TENTH Gym, Berlin 맵)

현재 주행 방식은 **Base MPPI 플래너 + C++ MPPI 컨트롤러(레이스라인 추종·장애물 회피)** 입니다.

## 폴더 구성

이 저장소를 `forza_ws`로 받고, 그 안에 `race_stack`을 따로 받아 빌드합니다.

```
forza_ws/
├── race_stack/              # 시뮬레이터·제어 스택 (별도 저장소, 이 저장소에는 없음)
├── mppi_base_planner/       # MPPI 플래너: 학습·gym 평가·ROS 노드 (checkpoint.pt 포함)
│   ├── model.py             #   신경망 (라이다 + 최근 명령 + 레이스라인 → 링별 θ, v 평균·분산)
│   ├── mppi_sampling.py     #   경로 cost (PathCost), 샘플링 노이즈, 가중평균
│   ├── gap_select.py        #   장애물 좌/우 묶음 선택
│   ├── planner.py           #   위를 묶은 Planner, 설정·체크포인트 불러오기, 경로 → 웨이포인트
│   ├── world.py, track.py   #   센서 값 → 관측, 레이스라인
│   ├── ros_node.py          #   ROS 노드 (/local_waypoints 발행)
│   ├── closed_loop.py       #   gym 폐루프 (평가·학습 풀 갱신, ROS 타이밍 흉내)
│   ├── evaluate.py, train.py
│   ├── sim/                 #   gym 연결, 장애물 배치 (race_manager 코드), 설정 sim.yaml
│   └── configs/             #   drive.yaml (주행 설정), train_t227.yaml (학습 설정)
└── controller/
    ├── cpp_pp/              # race_stack C++ PP 패치 + gym 포트 (pp_port.py)
    └── learned/             # 학습 컨트롤러: 제어 MPPI teacher → DAgger student → PPO
```

```bash
git clone https://github.com/autonomous-driving-2-2/driving_project.git forza_ws
cd forza_ws
git clone https://github.com/jimin1203/misys-forza-2026.git race_stack
```

- 코드에 `/home/misys/forza_ws` 경로가 들어 있습니다. 위치가 다르면 `mppi_base_planner/sim/sim.yaml`의 `race_stack` 경로를 고치거나 `ros_node.py --race-stack`으로 넘기세요.
- 학습 결과(`runs/`)는 올리지 않습니다.

## 플래너 동작

20 Hz마다 라이다 1080빔(앞쪽 720빔을 90빔으로 min-pool), 최근 명령 3개, 차 앞 레이스라인 16점을 신경망에 넣어
링 10개(반지름 0.4 m ~ 4.24 m) 위 경로 점의 각도·속도 분포를 얻고, 그 분포에서 128개 경로를 뽑아 cost로 채점합니다.
샘플을 장애물 좌/우 묶음으로 나눠 묶음별 가중평균 중 cost가 가장 낮은 경로를 고르고(직전 묶음 유지 보너스 200),
`/local_waypoints`로 보냅니다. 주행 설정은 `mppi_base_planner/configs/drive.yaml` 하나에 있습니다.

## gym 평가·학습

```bash
cd ~/forza_ws/mppi_base_planner
# 주행 설정 그대로 평가 (ROS 타이밍 흉내: 경로 지연 15±5 ms, 명령 지연 15 ms)
python3 evaluate.py --map berlin --obstacles 5 --seeds 2026 7 --laps 5 --latency 15 5 --act-delay 15 --pp-jitter 0.45 --start-back 0.5
# 설정 바꿔 보기
python3 evaluate.py --set cost.weights.collision=30 planner.K_eval=256
# 플래너 학습 (GPU 권장)
python3 train.py --config configs/train_t227.yaml --run my_run
```

## Base MPPI + C++ PP 실행

Base MPPI가 `/local_waypoints`에 경로와 점별 목표 속도를 보내고, C++ PP가 전방 곡률을 반영해 속도와 조향각을 계산한 뒤 `/drive`를 발행합니다.

### 최초 한 번 · PP 패치 적용과 빌드

```bash
cd ~/forza_ws/race_stack
git apply --check ../controller/cpp_pp/cpp_pp.patch && git apply ../controller/cpp_pp/cpp_pp.patch
source /opt/ros/humble/setup.bash && source install/setup.bash
colcon build --packages-select controller_cpp stack_master --symlink-install
```

패치 기준은 `race_stack` 커밋 `bfba899`입니다. 이미 적용했는지는 `git apply --reverse --check ../controller/cpp_pp/cpp_pp.patch`로 확인합니다.
패치에는 PP 소스, NUC2 파라미터, `hyhall12` 맵 속도 배율(`global_limit: 1.0`)이 포함됩니다.
gym 평가에 쓰는 C++ PP 값(`drive.yaml`의 `cpp_pp`: 횡가속 30, 감속 9.51, m_l1 0.33)은 패치의 기본값(4.8 / 2.2 / 0.35)과 다릅니다.

### 주행 · 터미널 5개

각 터미널에서 먼저 환경을 불러옵니다.

```bash
source /opt/ros/humble/setup.bash
source ~/forza_ws/race_stack/install/setup.bash
```

```bash
# 터미널 1 · 시뮬레이터와 위치추정 (측위 쓰려면 pose_source:=pf)
ros2 launch stack_master base_system_launch.xml map_name:=berlin pose_source:=gt

# 터미널 2 · 장애물과 랩 기록
ros2 launch race_manager race_manager_launch.xml map_name:=berlin seed:=2026 num_obstacles:=5 plot:=true

# 터미널 3 · MPPI 플래너
python3 ~/forza_ws/mppi_planner/ros_node.py --cpp-pp --race-stack ~/forza_ws/race_stack --samples 0

# 터미널 4 · MPPI 플래너 (configs/drive.yaml + checkpoint.pt)
cd ~/forza_ws/mppi_base_planner
python3 ros_node.py --map berlin --samples 0

# 터미널 5 · C++ PP로 경로 추종
ros2 launch controller_cpp controller_launch.xml mode:=PP racecar_version:=NUC2 LU_table:=SIM_linear
```

| 확인 명령 | 기대 결과 |
|---|---|
| `ros2 topic info /local_waypoints --verbose` | 발행자 1개, 노드 이름 `mppi_planner` |
| `ros2 topic info /drive --verbose` | 발행자 1개, 노드 이름 `controller` |

RViz에서 **Add → By topic → /mppi_planner/markers → MarkerArray**를 고르면 최종 경로(`plan`), 샘플, 묶음 후보가 보입니다.

## 학습 컨트롤러 (student)

C++ PP 대신 학습된 컨트롤러가 플래너 경로를 따라가며 `/drive`를 냅니다 (`controller/learned/models/student_pr11b_a18.pt`).
입력은 라이다, IMU(yaw rate, 가속도), 최근 명령, 플래너 경로 11점이고, 속도 GT는 쓰지 않습니다.

위 터미널 1~4는 같고, 터미널 5 대신 실행합니다 (C++ PP 등 다른 `/drive` 발행 노드는 띄우지 않음).

```bash
cd ~/forza_ws/controller/learned
python3 student_node.py --imu-mode vr --record ''
```

- `--imu-mode vr`: 횡가속도 입력을 `/car_state/odom` 속도 × IMU yaw rate로 계산합니다(학습 때와 같은 방식).
- 측위 패치(`#10_pf_localization`)를 쓰려면 터미널 1에서 `pose_source:=pf`.
- 알려진 약점: s≈22~24 m 헤어핀 안쪽에 장애물이 바짝 붙은 배치에서 멈출 수 있습니다. 플래너 경로 자체가 막히는 경우라 teacher도 같은 배치에서 멈춥니다.

학습 순서 (gym): `controller/learned/scripts/train_all.sh` — 제어 MPPI teacher 주행 기록 → DAgger 6회 → 48시드 평가로 최선 student → PPO 36회 → 48시드 평가.
gym 주행만 해 보려면 `STUDENT_IMU=ros python3 rollout.py --latency 15 5 --student models/student_pr11b_a18.pt`.

## MPPI 샘플링 개선 실험

양진우는 기존 NN을 유지한 공간 LP / Laguerre 노이즈와 이전 경로 유지 방식을 비교하고 있습니다. 기본 MPPI 실행은 그대로이며, [mppi_noise/README.md](mppi_noise/README.md)에 설정 전환 방법과 실험 한계를 정리했습니다. 현재 공유된 p60 모델의 진단 실험이며, 팀의 t148 모델이나 13초 기록보다 개선되었다고 검증한 결과는 아닙니다.

## 작업 규칙

- `main`에 직접 push하지 않습니다. 브랜치에서 작업한 뒤 Pull Request를 올려 merge합니다.
- 브랜치 이름은 `#번호_제목` 형식으로 만듭니다. 예: `#1_add_readme`

```bash
git checkout main && git pull
git checkout -b "#3_tune_mppi_cost"
# 작업 후
git add . && git commit -m "Tune MPPI cost weights"
git push -u origin "#3_tune_mppi_cost"
# GitHub에서 Pull Request 생성 → 리뷰 후 merge
```
