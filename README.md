# driving_project

F1TENTH 자율주행 레이싱 작업 공간입니다. (ROS 2 Humble, F1TENTH Gym, Berlin 맵)

현재 주행 방식은 **Base MPPI 플래너 + C++ MPPI 컨트롤러(레이스라인 추종·장애물 회피)** 입니다.

## 폴더 구성

이 저장소를 `forza_ws`로 받고, 그 안에 `race_stack`을 따로 받아 빌드합니다.

```
forza_ws/
├── race_stack/          # 시뮬레이터·제어 스택 (별도 저장소, 이 저장소에는 없음)
├── mppi_planner/        # 실행용 MPPI 플래너 (checkpoint.pt 포함)
├── mppi_base_planner/   # 플래너 학습·평가 코드
├── step_mppi_f1tenth/   # Step-MPPI 구현
├── tuning/              # 파라미터 튜닝 도구
├── tln_planner/         # MPPI 예측 필터·TLN 예외상황 대응 (양진우)
├── maps/berlin/         # Berlin 지도와 기준경로
├── localization/        # 측위 시험·평가 도구 (양진우)
├── lab/                 # 실습실 PC 평가 실행 (양진우)
└── patches/             # race_stack에 적용할 패치
```

```bash
git clone https://github.com/autonomous-driving-2-2/driving_project.git forza_ws
cd forza_ws
git clone https://github.com/jimin1203/misys-forza-2026.git race_stack
```

- 코드에 `/home/misys/forza_ws` 경로가 들어 있습니다. 위치가 다르면 `mppi_planner/config.yaml`의 `race_stack` 경로를 수정하세요.
- 학습 결과(`runs/`)는 올리지 않습니다.

## 최초 한 번 · 패치 적용과 빌드

`race_stack`은 별도 저장소라서 변경은 패치로 공유합니다. 컨트롤러는 `patches/controller_mppi.patch`,
측위(파티클 필터·EKF·위치 재발행)는 `patches/pf_localization.patch`입니다.
패치 기준은 `race_stack` 커밋 `bfba899`입니다. PNG 지도 로딩을 위해 `libpng-dev`가 필요하고,
스캔-지도 정합 보정이 지도 거리장을 만들 때 `scipy`를 씁니다(없으면 파티클 필터가 시작하지 못합니다).

```bash
sudo apt install -y libpng-dev python3-scipy
cd ~/forza_ws
git -C race_stack apply --check ../patches/controller_mppi.patch ../patches/pf_localization.patch
git -C race_stack apply ../patches/controller_mppi.patch ../patches/pf_localization.patch
cp -a maps/berlin race_stack/stack_master/maps/
source /opt/ros/humble/setup.bash
source race_stack/install/setup.bash
cd race_stack
colcon build --packages-select controller_cpp stack_master --symlink-install
colcon build --packages-select particle_filter frenet_odom_republisher state_estimation
```

이미 예전 `pf_localization.patch`를 적용했다면, 해당 파일을 되돌린 뒤 새 패치를 적용합니다.

```bash
cd ~/forza_ws/race_stack
git checkout bfba899 -- particle_filter utilities/nodes/frenet_odom_republisher state_estimation stack_master/launch/base_system_launch.xml
sudo apt install -y python3-scipy                            # 새 패치가 쓰는 라이브러리
rm -f state_estimation/state_estimation/drive_model_odom.py   # 패치가 새로 만드는 파일
git apply ../patches/pf_localization.patch
colcon build --packages-select particle_filter frenet_odom_republisher state_estimation stack_master
```

이전 버전의 `controller_mppi.patch`를 이미 적용했다면, 예전 파일을 되돌린 뒤 새 패치를 적용합니다.

```bash
cd ~/forza_ws/race_stack
git checkout bfba899 -- controller_cpp/CMakeLists.txt controller_cpp/package.xml
rm -f controller_cpp/include/mppi_tracker.hpp controller_cpp/include/clearance_grid.hpp \
      controller_cpp/include/raceline_avoider.hpp controller_cpp/include/hybrid_astar.hpp \
      controller_cpp/src/mppi_controller_node.cpp controller_cpp/launch/mppi_controller_launch.xml
git apply ../patches/controller_mppi.patch
```

## 주행 · 터미널 4개

각 터미널에서 먼저 환경을 불러옵니다.

```bash
source /opt/ros/humble/setup.bash
source ~/forza_ws/race_stack/install/setup.bash
export ROS_DOMAIN_ID=89 ROS_LOCALHOST_ONLY=1   # 다른 주행과 토픽이 섞이지 않게 분리
```

```bash
# 터미널 1 · 시뮬레이터, RViz, 측위(파티클 필터 + EKF)
ros2 launch stack_master base_system_launch.xml map_name:=berlin

# 터미널 2 · 장애물과 랩 기록 (터미널 1이 뜬 뒤)
ros2 launch race_manager race_manager_launch.xml map_name:=berlin seed:=2026 num_obstacles:=9 plot:=true

# 터미널 3 · MPPI 플래너
python3 ~/forza_ws/mppi_planner/ros_node.py --cpp-pp --race-stack ~/forza_ws/race_stack --samples 0

# 터미널 4 · C++ MPPI 컨트롤러 (앞의 노드가 뜬 뒤)
ros2 launch controller_cpp mppi_controller_launch.xml map_name:=berlin
```

- 주행 위치는 파티클 필터 추정값입니다(`pose_source` 기본값 `pf`). 시작 위치를 찍어 줄 필요 없이
  첫 스캔에서 레이스라인 주변을 탐색해 스스로 위치를 잡습니다(약 1초). GT(`pose_source:=gt`)는
  주행에 쓰지 않습니다(평가 감점). 비교 실험용으로만 아래 "측위" 절을 참고하세요.
- 정지할 때는 터미널 4 → 3 → 2 → 1 순서로 Ctrl+C 합니다.
- `/drive`를 발행하는 다른 컨트롤러를 같은 도메인에서 함께 실행하지 않습니다.
- 랩 기록은 터미널 2를 실행한 폴더의 `race_result/`에 저장됩니다.

### 연결 확인

| 명령 | 기대 결과 |
|---|---|
| `ros2 topic info /local_waypoints --verbose` | 발행자 1개, `mppi_planner` |
| `ros2 topic info /drive --verbose` | 발행자 1개, `mppi_controller` |
| `ros2 topic info /car_state/odom --verbose` | 발행자 1개 `frenet_odom_republisher`, 구독자에 `mppi_controller` |
| `ros2 node info /mppi_controller \| grep odom` | `/car_state/odom` (`/car_state/odom_GT`가 아니어야 함) |

RViz에서 **Add → By topic**으로 `/mppi_controller/reference`(따라가는 경로), `/mppi_controller/prediction`(예측 궤적)을 추가하면 컨트롤러 동작을 볼 수 있습니다.

## 컨트롤러 동작

- 장애물이 없으면 전역 레이스라인(`/global_waypoints`)을 그대로 따라갑니다. 그래서 직선에서 좌우로 흔들리지 않습니다.
- 라이다로 레이스라인 위 장애물이 보이면 15 m 앞까지 옆으로 비켜 가는 경로를 만듭니다(`raceline_avoider.hpp`). 이때 차체 충돌, 회전 반경, 보이지 않는 구간을 함께 검사합니다.
- 회피 경로를 1.5초 넘게 찾지 못하면 MPPI 플래너 경로로 넘어갑니다.
- 차폭에 맞춘 충돌 반경(0.17 m)을 씁니다. 라이다 사각지대의 장애물은 3초 동안 기억합니다.
- 충돌 위험이 생기면 여유가 큰 쪽으로 조향하며 제동합니다. 후진 명령은 내보내지 않습니다.
- 장애물이 멀 때는 레이스라인 근처에 머물다가 가능한 한 늦게 비켜 갑니다(`late_gain`, `late_distance`). 차가 실제로 한쪽으로 0.1 m 이상 나가기 전까지는 새 정보를 보고 반대쪽으로 바꿀 수 있습니다. 대신 좌우로 오락가락하지 않도록 약한 히스테리시스를 둡니다.
- 시뮬레이터가 잠시 멈추면(모든 입력이 동시에 끊김) 정지 명령이나 초기화 없이 그대로 기다립니다. 장애물 기억 시간은 시뮬레이션 시간으로 셉니다.
- 라이다 스캔은 스캔과 같은 순간의 차 위치로 지도 좌표에 올립니다(`odom_pose_for_scan`). map 좌표 오도메트리(`/car_state/odom_GT`)는 스캔과 시각이 같지만, `/car_state/pose`는 평균 약 19 ms 어긋납니다. 어긋난 위치로 투영하면 벽 점이 빈 공간에 가짜 장애물로 나타나 좁은 통로를 막았습니다. (측위 적용 후에는 `odom_topic` 기본값이 `/car_state/odom`입니다. 파티클 필터 위치를 스캔 시각으로 찍고 EKF 이동량으로 현재 시각까지 예측한 map 좌표 오도메트리이며, 스캔 투영 방식은 같습니다. 아래 "측위" 절 참고.)
- 같은 순간의 위치가 스캔보다 약 10 ms 늦게 들어오므로, 그 사이 차가 움직인 만큼 속도와 회전 속도로 보정합니다(`extrapolate_scan_pose`). 가짜 장애물 점 비율이 25%에서 1%로 줄었습니다.
- 회피 경로의 속도를 정할 때 곡률은 0.8 m 구간으로 계산합니다(`raceline_curvature_window`). 경로를 칸으로 나눠 생기는 가짜 곡률 때문에 코너마다 감속하던 문제를 줄인 것입니다.
- 장애물 근처 통과 속도는 2.2 + 17 × (여유 − 0.18) m/s를 넘지 않게 합니다(`clearance_speed_base`, `clearance_speed_gain_avoid`).
- 안전한 움직임이 하나도 없다고 나오면, 차의 실제 감속 능력(9 m/s²)으로 한 번 더 계산해서 피할 길을 찾습니다(`emergency_braking`). 평소 판단은 6 m/s² 기준입니다.
- 조향각에 따른 속도 상한과 MPPI 횡가속 벌점은 타이어 미끄러짐을 포함한 단일 트랙 모델의 정상 선회로 계산합니다(`dynamic_steer_cap`).
- 감속 계획의 반응 지연은 0.05초입니다(`profile_lag`).
- 가속할 때는 0.05초 뒤 도달 속도를 상한과 비교합니다. 시뮬레이터 속도 제어가 비례 제어라서, 명령을 목표 속도로 막으면 가속이 끝 무렵 크게 줄어듭니다(`servo_lead`).
- 장애물 회피 경로는 장애물과 0.7 m 이상 떨어지는 쪽을 선호합니다(`avoid_soft_clearance`). 벽은 0.5 m입니다(`wall_soft_clearance`). 벽까지 0.7 m로 하면 장애물이 없는 구간에서도 레이스라인을 벗어나 느려집니다. 붙어서 지나가면 좁은 곳 감속이 걸려 오히려 느려집니다.
- 랩타임 측정 주의: 기록 시각이 가끔 약 1초 건너뛰어(시스템 시계), 그 랩이 약 1초 길게 기록됩니다. "(보정)" 값은 이 건너뜀을 뺀 값입니다.
- 알려진 문제: 장애물과 대각선 벽 사이 좁은 틈(s≈15 m)에서 드물게 벽에 닿습니다(검증한 seed 39개 중 1번). 첫 랩에서 멈추는 경우가 있습니다.
- 멈춤 대부분은 s≈24 m 헤어핀에서 납니다. 바깥으로만 지나갈 수 있는 장애물이 보이는 거리 2~3 m 안에 있을 때입니다(seed 301~320에서 20개 중 6개, 다른 seed 20개에서는 1개).
- 실험 파라미터(기본값 꺼짐): `anchor_tolerance`/`anchor_obstacle_range`(장애물이 없을 때 직전 경로에서 시작), `hold_on_last_plan`(경로가 잘리면 마지막 경로를 따라 제동), `avoid_max_curvature`, `tight_curve_speed`, `command_delay`, `detour_lateral_acc`, `clearance_speed_obstacle_range`.
- 옆으로 비켜 갈 수 있는 범위는 웨이포인트 파일의 트랙 경계값(`d_left`/`d_right`)이 아니라 실제 지도의 벽으로 판단합니다(`map_bounds`, 최대 ±1.4 m). 일부 구간은 경계값이 실제 지도보다 훨씬 좁기 때문입니다.
- 회피 경로의 곡률은 레이스라인 자체의 곡률과 옆으로 움직이는 곡률을 합친 실제 곡률로 제한합니다(`total_curvature`). 급한 코너 안에서 차가 따라갈 수 없는 S자 경로를 만들지 않습니다.
- 장애물을 지난 뒤에는 레이스라인으로 급하게 꺾지 않고, 빠른 구간에서는 완만하게 합류합니다(`w_merge`). 늦게 비켜 가기 가중은 차가 레이스라인 위에 있을 때만 적용합니다.
- 다음 실험 기능은 코드에 들어 있지만 기본으로 꺼 두었습니다: `contingency`, `astar_fallback`, `rect_footprint`, `soft_obstacles_only`, `w_unknown`

기본 설정(`mppi_controller_launch.xml`)

| 항목 | 값 |
|---|---|
| 최고속도 | 8.5 m/s |
| 횡가속도 | 7.75 m/s² |
| 가속 / 제동 | 7 / 6 m/s² (비상시 다시 계산할 때는 9 m/s²) |
| 조향 속도 | 3 rad/s |

실행할 때 바꿀 수 있습니다. 예: `ros2 launch controller_cpp mppi_controller_launch.xml map_name:=berlin max_speed:=7.0`

## 결과

Berlin, 장애물 9개 요청, seed당 100초, 시뮬레이터 시간 기준이며 각 시험의 첫 랩은 제외했습니다.

| 버전 | seed | 완주 랩 | 랩타임 중앙값 | 최고 | 충돌 | 멈춤 |
|---|---|---|---|---|---|---|
| 이전 컨트롤러 | — | — | 약 20~25초 | 18.03초 | 발생 | 있음 |
| 늦게 비켜 가기 추가 | 2026·7·42·100·5 | 22 | 13.09초 | 11.97초 | 0 | 2 |
| 지도 기준 범위·합류 개선 | 2026·7·42·100·5 | 30 | 12.22초 | 11.07초 | 0 | 0 |
| 지도 기준 범위·합류 개선 | 11·23·31·57·88 | 23 | 12.20초 | 11.38초 | 0 | 2 |
| 스캔 투영 시각 맞춤 | 2026·7·42·100·5 | 24 | 12.22초 | 11.18초 | 0 | 1 |
| 스캔 투영 시각 맞춤 | 11·23·31·57·88 | 29 | 11.94초 | 11.24초 | 0 | 1 |
| 외삽, 코너 곡률 구간, 장애물 근처 속도 조정 | 2026·7·42·100·5 | 32 | 11.96초 | 10.80초 | 0 | 0 |
| 외삽, 코너 곡률 구간, 장애물 근처 속도 조정 | 11·23·31·57·88 | 30 | 11.96초 | 11.19초 | 0 | 1 |
| +비상시 실제 감속, 속도 상한 8.5 / 7.75 | 2026·7·42·100·5 | 33 | **11.94초** | 10.80초 | **0** | 0 |
| 위와 같음 | 11·23·31·57·88 | 30 | 12.03초 | 10.99초 | 0 | 1 |
| 위와 같음 | 3·13·21·64·77 | 32 | 12.06초 | 10.48초 | 0 | 1 |
| 위와 같음 | 90·99·120·150·200 | 32 | 12.09초 | 11.02초 | 0 | 0 |
| +타이어 미끄러짐 반영 조향 상한, 감속 지연 0.05초, 가속 명령 개선 | 2026·7·42·100·5 | 35 | **11.40초** | 10.45초 | 0 | 0 |
| 위와 같음 | 11·23·31·57·88 | 32 | 11.67초 | 10.50초 | 0 | 1 |
| 위와 같음 | 3·13·21·64·77 | 35 | 11.58초 | 10.44초 | 0 | 0 |
| 위와 같음 | 90·99·120·150·200 | 34 | 11.40초 | 10.72초 | 1 | 1 |
| 위와 같음 | 201~209 (9개) | 약 56 | 약 11.7초 | 10.40초 | 0 | 3 (첫 랩 2) |
| +장애물과 떨어지려는 거리 0.6 m | 2026·7·42·100·5 / 11·23·31·57·88 | 60 | **11.06초** (보정) | 10.23초 | 1 | 2 |
| 위와 같음 | 3·13·21·64·77 / 90·99·120·150·200 | 70 | 11.09초 (보정) | 10.15초 | 0 | 0 |
| 위와 같음 | 301~320 (20개) | 117 | 11.11초 (보정) | 9.96초 | 0 | 7 |
| +떨어지려는 거리 0.7 m | 2026·7·42·100·5 / 11·23·31·57·88 | 67 | **11.06초** (보정) | 10.32초 | **0** | 1 |
| 위와 같음 | 3·13·21·64·77 / 90·99·120·150·200 | 70 | 11.04초 (보정) | 10.41초 | 0 | 0 |
| 위와 같음 | 301~320 (20개) | 127 | 11.12초 (보정) | 10.22초 | 0 | 5 |
| **현재 (+벽은 0.5 m, 장애물만 0.7 m)** | seed 20개 (2026~200) | 137 | **11.02초** (보정) | **9.80초** | **0** | 1 |
| **현재** | 301~320 (20개) | 121 | **11.10초** (보정) | 10.09초 | **0** | 6 |

참고: WSL 시계가 뒤로 돌아가는 문제가 있으면 race_manager의 랩 기록이 실제보다 길게 나올 수 있습니다. 현재 환경에서는 해결되었습니다.

남은 문제는 다음과 같습니다.

- 장애물 두 개가 1 m 정도 간격으로 엇갈려 붙어 있으면, 뒤 장애물이 늦게 보여서 방향을 정한 뒤에 막다른 길인 것을 알게 될 때가 있습니다. 그 자리에서 충돌 없이 멈춥니다.
- seed 2026 5랩째 배치는 오프라인 경로 탐색으로 확인한 결과, 안전 여유(2 cm)를 두고는 통과할 경로가 없습니다.
- 최고속도 9 m/s, 횡가속도 8은 비상 재계산을 넣은 뒤에도 충돌이 1번 나서 채택하지 않았습니다.

## 측위 (양진우)

평가 규칙상 주행 중 Ground Truth(자차 위치 등)를 쓰면 감점이라, 주행 위치를 라이다 기반 파티클 필터(PF)로 바꾸고
속도도 GT 오도메트리(`/car_state/odom_GT`) 대신 구동 명령으로 계산합니다. 주행 중 GT 토픽은 하나도 쓰지 않습니다.
변경은 `patches/pf_localization.patch`(race_stack의 `particle_filter`, `frenet_odom_republisher`, `state_estimation`,
`stack_master/launch/base_system_launch.xml`)와
`patches/controller_mppi.patch`의 `odom_topic` 인자입니다.

```
/scan ─┐
       ├─ particle_filter ── /pf/viz/inferred_pose (스캔 시각) ─┐
/early_fusion/odom (EKF: 구동 명령 속도 + IMU yaw rate) ─────────┴─ frenet_odom_republisher
   ↑ /drive_model/odom ← drive_model_odom (/drive 속도 명령 + 시뮬레이터 속도 모델, PF 위치로 점검)
                                                                     └─ /car_state/pose, /car_state/odom (EKF 이동량으로 현재 시각까지 예측, 50 Hz)
                                                                          → MPPI 플래너, C++ MPPI 컨트롤러
```

| 변경 | 이유 | 효과 |
|---|---|---|
| PF 위치에 측정 시각을 찍음 (`pose_stamp_source`, 기본 `scan`) | 계산이 끝난 시각을 찍어 소비자는 항상 과거 위치를 받았음. EKF 시각을 찍으면 스캔(더 최신)보다 ~10 ms 앞서 나감 | 위치 RMSE 11.2 → 3.4 cm, heading p95 → 0.57° |
| 레이스라인 기반 자동 초기화 (`init_mode`, 기본 `raceline`) | 기존 전역 초기화는 Berlin에서 수렴 실패(16 m 오차). 사람이 시작 위치를 찍어야 했음 | 레이스라인 주변 후보 6만 개를 첫 스캔으로 채점, 0.75초 만에 수렴. 맵 데이터와 실시간 스캔만 사용, 좌표 하드코딩 없음 |
| 초기화 전에는 위치를 내보내지 않음 | 첫 1초 동안 엉터리 위치(수 m 오차)가 컨트롤러로 나갔음 | 시작 직후 이상값 제거 |
| 위치 전방 예측 (`frenet_odom_republisher`, `forward_predict`) | PF 위치가 50~80 ms 늦게 도착 (8.5 m/s에서 ~0.5 m) | 도착 지연 p50 8~12 ms, p95 ~23 ms |
| EKF: IMU 방향(orientation) 대신 yaw rate만 융합 | 평가 때 IMU에 노이즈가 들어가면 heading이 흔들려 벽이 가짜 장애물로 보임 | 노이즈 강함에서 heading p95 3.10 → 0.84°, 가짜 장애물 2.48 → 0.21 % |
| EKF: vx, vy 프로세스 노이즈 0.025 → 2.0 | EKF 속도가 실제보다 64 ms 늦게 따라가 급제동 때 위치 예측이 앞서 나감 | 지연 6 ms, 노이즈 강건성 유지 |
| 거리 계산 `range_method: glt`, `theta_discretization: 360` (`localize.yaml`) | 기존 레이마칭은 갱신당 ~14 ms라 부하가 크면 PF가 갱신을 건너뜀. SynPF가 쓰는 lookup table 방식 | 광선 계산 5배 빠름, 정확도 동일(heading p95 0.62°). 노트북 실주행 무충돌 랩 13 → 30, 충돌 4 → 2 |
| 속도를 구동 명령으로 계산 (`drive_model_odom`, EKF `odom0`) | `/car_state/odom_GT`는 시뮬레이터 상태를 그대로 내보내는 GT. 평가 때는 오도메트리에 노이즈도 들어감 | 속도 RMSE 0.009 m/s (odom_GT 0.007, odom_GT+노이즈 강함 0.191). 아래 "GT 없는 속도 추정" |
| 컨트롤러 `odom_topic` 기본값 `/car_state/odom` | 기존 `/car_state/odom_GT`(GT) 사용 제거 | GT 비교 실험 때만 `odom_topic:=/car_state/odom_GT` |
| PF를 스캔 도착 때 갱신 (`update_trigger`, 기본 `scan`) | 기존에는 EKF 메시지(50 Hz)가 올 때 갱신해, 이동량은 EKF 시각 기준·측정은 최신 스캔 기준이라 최대 ~10 ms 어긋남 | 이동량을 EKF 오도메트리에서 스캔 시각으로 보간. 녹화 재생 위치 RMSE 2.57 → 2.30 cm |
| 스캔-지도 정합으로 출력 위치 미세 보정 (`refine`, 기본 켬) | 파티클 평균은 파티클 간격·빔 120개 근사 때문에 수 cm 오차. 시뮬레이터 라이다는 평가 때도 노이즈가 없어 지도와 거의 정확히 맞음 | 전체 빔 540개 끝점을 지도 부호 거리장(SDF)의 벽면에 맞추는 Gauss-Newton 6회(갱신당 ~1 ms, 스캔 정합 방식, Cartographer 등의 likelihood-field 정합과 같은 원리). 파티클은 그대로 두고 보정량 15 cm·2° 이하일 때만 사용. 시뮬레이터 레이캐스트가 벽 칸 안쪽에서 멈추는 만큼(−3 cm, 녹화 데이터로 오프라인 보정한 지도·센서 상수)을 반영. 녹화 재생(노이즈 강함): 위치 RMSE 2.83 → **0.78 cm**, 횡방향 1.49 → **0.21 cm**, heading p95 0.55 → **0.28°**. 장애물 5개 합성에서도 0.81 cm. 노트북 실주행: RMSE 약 2.6 → 1~2 cm. PF CPU 한 코어의 25 → 31 % |
| 위치 상실 watchdog (`relocalize`, **기본 켬**) | 위치를 한 번 잃으면 PF가 스스로 돌아오지 못함. 장애물은 빔을 짧게만 만들므로, 지도보다 길게 읽히는 빔("벽을 뚫는 빔")이 많거나 스캔-지도 정합도(벽 5 cm 안에 끝나는 빔 비율)가 0.35 미만인 갱신이 15번 이어지면 위치가 틀린 것 | 레이스라인 후보 6만 개 중 서로 다른 상위 40개를 전체 스캔 정합으로 다시 채점해, 정합도 0.6 이상이고 현재보다 0.15 이상 좋을 때만 옮김(빔 120개 점수 하나만 믿으면 비슷한 구간으로 잘못 옮겨 다시 잃었음). 녹화 재생(노이즈 강함): 일부러 틀린 위치 3번 모두 **0.5~0.65초**에 복구(이전 방식은 RMSE 1.4 m, 잘못된 재초기화 반복). 장애물 5개 정상 주행 오작동 0회, 노트북 실주행 9회(장애물 1/3/5 × seed 2026·7·42) 재초기화 0회·충돌 0회 |
| 속도 모델이 위치 순간 이동을 무시 (`drive_model_odom` `jump_speed`) | 재초기화로 PF 위치가 수 m 옮겨지면 속도 모델의 라이다 점검이 이를 이동 속도로 읽어 속도를 최대 6 m/s 잘못 보정했고, 그 때문에 PF가 다시 위치를 잃었음 | 15 m/s·8 rad/s 넘는 위치 변화가 오면 점검 구간을 새로 시작, 보정량도 차가 낼 수 있는 속도 안으로 제한. 납치 재생 EKF 속도 RMSE 1.61 → 0.027 m/s |
| 오도메트리 튐 대비 (`motion_dispersion_lon_rel` 0.3, `collapse_recover`) | 노트북이 느려지면 시뮬레이터 한 스텝(10 ms)에 시각 도장이 30 ms 넘어가 EKF가 12~20 cm를 더 적분하고, 파티클 가중치가 모두 0이 되어 위치를 잃었음 (레이스 124.8 s) | 파티클 이동 노이즈를 진행 방향으로 속도 비례(30 %) 추가, 가중치 합이 0이면 넓은 범위(30 cm) 스캔-지도 정합으로 즉시 복구. EKF에 15~25 cm 튐 30회를 넣은 재생: RMSE 2.02 → 0.84 cm, 최대 28.4 → 11.0 cm, 재초기화 1 → 0회 (`localization/odom_glitch_relay.py`, `GLITCH=4`) |

**GT 사용 점검 (레이스 실행 경로 전체):**
- EKF 속도 입력(`ekf_sim.yaml`의 `odom0`)은 `/drive_model/odom`입니다. `/car_state/odom_GT`는 `odom_source:=gt`(비교 실험용)일 때만 씁니다.
- `mppi_planner/ros_node.py`의 `/car_state/pose_GT` 구독은 `--debug`일 때만 켜집니다(기본 실행에서 꺼짐).
- `pose_source:=gt`, `odom_source:=gt`, `odom_topic:=/car_state/odom_GT`는 비교 실험용 옵션이며 기본값이 아닙니다.
- `race_manager`는 채점기라 GT를 읽습니다(수정 금지 대상).

### GT 없는 속도 추정 (`drive_model_odom`)

시뮬레이터는 0.01초마다 속도 명령(`/drive`)을 P 제어로 따라가며 가속도를 한계(`a_max`, `v_switch`)로 자릅니다
(`f1tenth_gym`의 `pid`, `accl_constraints`). `state_estimation/drive_model_odom.py`는 컨트롤러가 보낸 명령에 같은 모델을
돌려 속도를 계산합니다. 실차 VESC가 모터 명령으로 속도를 아는 것과 같은 방식이고, 차량 값은 `stack_master/config/SIM/sim_params.yaml`에서 읽습니다.
IMU 메시지의 시각만 스텝 시계로 씁니다(값은 쓰지 않음). 1초 동안의 PF 이동 거리와 모델 예측을 비교해 0.3 m/s 넘게
어긋나면(벽에 걸림 등) 라이다 쪽으로 보정합니다. 명령에는 평가 노이즈가 들어가지 않아 오도메트리 노이즈와 무관합니다.

시도했다가 버린 방법: PF 위치를 미분한 속도(오차 0.4 m/s, 지연 66 ms), 시뮬레이터 IMU 가속도 적분
(물리 스텝이 빠질 때 값이 누락되는 차분값이라 1 m/s 넘게 표류).

녹화 재생 (Berlin 153초, `replay_loc_bag.sh`, 속도 RMSE / 위치 RMSE / heading p95):

| EKF 속도 입력 | 노이즈 없음 | 노이즈 강함 |
|---|---|---|
| `drive_model_odom` (현재) | 0.009 m/s / 2.7 cm / 0.51° | 0.009 m/s / 2.8 cm / 0.55° |
| `/car_state/odom_GT` (이전) | 0.007 m/s / 2.5 cm / 0.49° | 0.191 m/s / 3.1 cm / 0.53° |

노트북 실주행 (`run_race_eval.sh`, `LAPTOP=1`, seed 2026, 180초, 무충돌 연속 랩 / 충돌):

| 장애물 | `drive_model_odom` | `odom_GT` (`ODOM_SRC=gt`) |
|---|---|---|
| 1개 | 10 / 0 (최고 10.603초) | 2 / 1 (최고 10.566초) |
| 3개 | 1 / 0 (장애물 앞 정지) | 0 / 1 |
| 5개 | 1 / 0 (장애물 앞 정지) | 2 / 1 |

장애물 3/5개의 정지는 두 설정 모두 같은 곳(x≈-1, y≈-4)에서 컨트롤러가 `hold`로 멈추는 것이며 측위 오차와는 무관합니다.
시드 1개, 노트북 결과라 편차가 큽니다.

### 시도했으나 채택하지 않은 것 (기여 기록용, 최종 코드에서는 기본값 꺼짐)

외부 연구 SynPF(Lim et al., *Robustness Evaluation of Localization Techniques for Autonomous Racing*, DATE 2024;
[ForzaETH/particle_filter](https://github.com/ForzaETH/particle_filter), MIT License)의 기법을 이식해 같은 녹화 데이터로 비교했습니다.
시뮬레이터 스캔이 깨끗해 기존 PF와 차이가 없거나 오히려 나빠서 옵션으로만 남겼습니다.

| 옵션 | 내용 | 결과 |
|---|---|---|
| `motion_model:=tum` | 이동량에 비례하는 노이즈, 고속일수록 heading 노이즈 축소 | 위치 RMSE 4 → 7~9 cm, heading 순간 뒤집힘 발생 |
| `sensor_model:=synpf` | 정규화된 hit/short 분포, 미터 단위 시그마 | 노이즈 없음에서 동일, 강한 노이즈 실주행에서 위치 상실 1회 |
| `beam_layout:=boxed` | 차 주변 직사각형 통로에 빔 21개를 균등 배치 | 계산은 가벼우나 정확도 이득 없음 |

### 측위 성능 지표와 시험 도구 (`localization/`)

우리 스택 기준 지표: **가짜 장애물 비율**(컨트롤러와 같은 방식으로 스캔을 투영했을 때 벽에서 10 cm 넘게 떨어진 점의 비율),
위치·heading 오차, 위치 도착 지연, 시작 수렴. GT는 오프라인 채점에만 쓰고 차에는 전달하지 않습니다.

| 도구 | 용도 |
|---|---|
| `pose_error_recorder.py` | 주행 위치를 GT와 시각 기준으로 비교, 가짜 장애물 비율 계산 |
| `record_loc_bag.sh` / `replay_loc_bag.sh` | 센서 데이터와 구동 명령을 한 번 녹화해 여러 설정에 똑같이 재생 (공정한 A/B 비교, `ODOM_SRC=gt`로 이전 방식 비교) |
| `velocity_error.py` | 재생 때 EKF 속도를 시뮬레이터 속도와 비교 (RMSE, 지연) |
| `noise_relay.py` | 오도메트리·IMU에 노이즈 주입 (평가 노이즈 대비, 세기 none/low/mid/high) |
| `scan_obstacle_relay.py` | 재생 스캔에 맵에 없는 장애물 합성 (장애물 1/3/5개 대비) |
| `run_loc_test.sh` | PF 위치로 기본 PP를 주행시키며 측위 측정 |
| `run_race_eval.sh` | 평가 형식(장애물 1/3/5, 3분, 10바퀴)으로 전체 스택 실행, pf/gt 랩 기록 표 |

녹화 재생 결과 (Berlin 153초, 위치 RMSE / heading p95 / 가짜 장애물):

| 조건 | 결과 |
|---|---|
| 노이즈 없음 | 3.2 cm / 0.57° / 0.07 % |
| 노이즈 강함 | 3.6 cm / 0.62° / 0.07 % |
| 장애물 5개 + 노이즈 강함 | 3.5 cm / 0.57° / +0.05 %p (실제 장애물 점 제외) |
| (참고) 기존 EKF 설정, 노이즈 강함 | 4.2 cm / 3.10° / 2.48 % |

노트북 실주행 (`run_race_eval.sh`, `LAPTOP=1`, Berlin, seed 2026, 평가 형식 180초·최대 10바퀴, 무충돌 연속 랩 / 최고 랩):

| 장애물 | pf (측위) | gt (비교용) |
|---|---|---|
| 1개 | 10 / 10.42초 | 10 / 10.615초 |
| 3개 | 3 / 10.949초 (벽 충돌, 직전 1초 측위 오차 3.3 cm·0.3°) | 5 / 10.541초 (충돌) |
| 5개 | 4 / 11.44초 (장애물 옆 멈춤) | 4 / 10.886초 (멈춤) |

장애물 3/5개, seed 7·42·100, 각 90초 6회 합계: pf 무충돌 랩 30·충돌 2, gt 18·충돌 2.

센서 노이즈를 넣은 pf 실주행 (`NOISE=mid|high`, seed 2026, 120초): 측위 위치 p95 5.5~7.6 cm, heading p95 0.60~0.80°,
측위 때문에 늘어난 가짜 장애물 0.00~0.10 %p. 무충돌 랩: 중간 노이즈 장애물 1개 10바퀴(10.665초)·3개 5바퀴(충돌 없음),
강한 노이즈 장애물 1개 4바퀴(정지 직전 헤어핀 벽 접촉, 측위 오차 1.1 cm)·3개 6바퀴(충돌 없음).
남은 충돌·멈춤은 gt에서도 같이 나며 측위 오차가 작을 때 일어나서 컨트롤러 쪽 과제로 봅니다.
노트북은 CPU가 부족해 실행마다 편차가 큽니다. 최종 판단은 실습실 PC에서 합니다.

스캔-지도 정합 보정·watchdog 적용 후 (노트북, seed 2026, 180초, `NOISE=high`): 측위 RMSE 0.95~1.69 cm, heading p95 0.20~0.33°, 재초기화 0회.
무충돌 랩 장애물 1/3/5개 = 7 / 4 / 4. 충돌 1회와 멈춤은 모두 헤어핀(x −3~−1, y −5~1)에서 컨트롤러가 `planner`/`hold` 모드로 멈춘 경우이며,
그때 측위 오차는 1 cm 이하였습니다.

### 팀원 실행 안내 · 사양 좋은 PC에서 측위 평가 돌리기

노트북은 CPU가 부족해 랩 기록 편차가 큽니다. 코어가 많은 PC(8코어 이상 권장, GPU는 거의 쓰지 않음)에서
아래 순서대로 실행하고 **마지막에 출력되는 표**를 양진우에게 보내 주세요. 사람이 조작할 것은 없습니다.

**1. 준비** (처음 한 번. 이미 위 "최초 한 번 · 패치 적용과 빌드"를 마쳤다면 측위 패치만 새로 적용)

- `race_stack` 저장소(`jimin1203/misys-forza-2026`)는 비공개라 접근 권한이 있어야 받을 수 있습니다.
- 패치 기준은 `race_stack` 커밋 `bfba899`입니다(`git -C race_stack log -1 --format=%h`로 확인).
- 코드에 `/home/misys/forza_ws` 경로가 들어 있으니 같은 경로에 두는 것이 가장 간단합니다.

```bash
cd ~/forza_ws
git fetch origin && git checkout -B '#11_gt_free_odometry' 'origin/#11_gt_free_odometry'   # 원격 브랜치 상태로 맞춤
cd race_stack
git checkout bfba899 -- particle_filter utilities/nodes/frenet_odom_republisher state_estimation stack_master/launch/base_system_launch.xml   # 예전 측위 패치 되돌리기
rm -f state_estimation/state_estimation/drive_model_odom.py
git apply --check ../patches/pf_localization.patch && git apply ../patches/pf_localization.patch
source /opt/ros/humble/setup.bash && source install/setup.bash
colcon build --packages-select particle_filter frenet_odom_republisher state_estimation stack_master
```

`git apply --check`에서 오류가 나면 멈추고 알려 주세요(다른 패치가 같은 파일을 바꿨다는 뜻).

**2. 실행** (각 줄 약 35분: 장애물 1/3/5개 × seed 3개 × 180초. 실행 중에는 다른 ROS 노드를 띄우지 않습니다)

```bash
cd ~/forza_ws
# A. watchdog 끔
PF_ARGS="-p relocalize:=false" localization/run_race_eval.sh ~/eval_wd_off pf "1 3 5" "2026 7 42" 180 | tee ~/eval_wd_off.txt
# B. watchdog 켬 (현재 기본 설정)
PF_ARGS="-p relocalize:=true"  localization/run_race_eval.sh ~/eval_wd_on  pf "1 3 5" "2026 7 42" 180 | tee ~/eval_wd_on.txt
# (선택) C. GT 기준 비교용 — 주행 성능의 상한 참고, 실제 평가에는 쓰지 않음
localization/run_race_eval.sh ~/eval_gt gt "1 3 5" "2026 7 42" 180 | tee ~/eval_gt.txt
```

A와 B는 같은 조건(PF를 같은 방식으로 재시작)에서 watchdog만 다릅니다.
`LAPTOP=1` 없이 실행하면 RViz가 켜진 채로 돕니다(채점 때와 비슷한 조건). 시간이 되면 RViz를 끈 비교도 한 줄 더 돌려 주세요.

```bash
# (선택) D. A와 같은 설정, RViz 끔 — RViz 부하가 결과에 주는 영향 확인
NOVIZ=1 PF_ARGS="-p relocalize:=false" localization/run_race_eval.sh ~/eval_wd_off_noviz pf "1 3 5" "2026 7 42" 180 | tee ~/eval_wd_off_noviz.txt
```

**3. 결과 보내기**

`~/eval_wd_off.txt`, `~/eval_wd_on.txt`(선택 `~/eval_gt.txt`)의 마지막 표를 보내 주세요. 표 형식:

```
run                          laps clean_laps  best_lap collisions reloc
pf_obs1_seed2026               15         10     10.42          0     0
```

| 열 | 뜻 |
|---|---|
| `clean_laps` | 첫 충돌 전까지 연속 무충돌 랩 (최대 10, 평가 지표) |
| `best_lap` | 무충돌 완주 랩 중 최고 기록(초, 평가 지표) |
| `reloc` | watchdog이 위치를 다시 잡은 횟수 |

**Claude Code에게 맡길 때:** `~/forza_ws`에서 Claude Code를 열고 아래 글을 그대로 붙여 넣으면 됩니다.

```text
README.md의 "측위 → 팀원 실행 안내"를 그대로 실행해 줘. 규칙:
1. 코드와 설정 파일은 고치지 말고, README에 적힌 명령만 실행해.
2. 1단계 전에 `git -C race_stack status --short`를 보여 줘. particle_filter,
   utilities/nodes/frenet_odom_republisher, state_estimation 폴더나
   stack_master/launch/base_system_launch.xml에 내가 만든 수정이 있으면
   되돌리기 전에 멈추고 물어봐 (git checkout이 그 수정을 지운다).
3. `git apply --check`나 빌드가 실패하면 멈추고 오류를 보여 줘. 우회하지 마.
4. 2단계의 A, B, C(가능하면 D) 명령은 한 줄에 약 35분 걸리니 백그라운드로 하나씩 차례로 돌리고,
   동시에 두 개를 돌리지 마. 실행 중에는 다른 ROS 노드를 띄우지 마.
5. 끝나면 ~/eval_*.txt 마지막 표를 모아서 보여 주고, reloc이 1 이상인 실행은
   그 폴더 pf.log의 RELOCALIZED 줄도 같이 보여 줘.
```

**판단 기준:** A에서 `reloc`은 항상 0입니다. B에서 `reloc`이 0이고 랩 결과가 A와 비슷하면 watchdog은 평소 주행을 방해하지 않는 것입니다
(노트북 9회에서 확인해 기본값을 켰습니다. 사양 좋은 PC에서도 같은지 확인하는 단계입니다). B에서 `reloc`이 1 이상이면 그 실행 폴더(`~/eval_wd_on/pf_obs*_seed*/`)의 `pf.log`에서 `RELOCALIZED` 줄을 함께 보내 주세요.

기타 옵션: 코어가 적은 PC에서는 `LAPTOP=1`을 앞에 붙입니다(노드별 코어 고정, RViz 끔). `REC=1`을 붙이면 측위 오차(GT 대비, 오프라인 채점용)도 함께 기록하고,
`NOISE=mid` 또는 `NOISE=high`를 붙이면 평가 때처럼 오도메트리·IMU에 노이즈를 넣습니다.

## 다른 실행 모드

**Base MPPI + Python PP**: 위 주행의 터미널 1, 2 다음에 아래 명령만 실행합니다.

```bash
python3 ~/forza_ws/mppi_planner/ros_node.py
```

**Base MPPI + C++ PP**

1. `race_stack`에 `patches/cpp_pp.patch`를 적용하고 빌드합니다.
2. 터미널 1, 2 다음에 상태 머신, MPPI 플래너, PP 컨트롤러를 실행합니다.

```bash
ros2 run state_machine state_machine --ros-args -r __node:=state_machine \
  --params-file "$(ros2 pkg prefix --share stack_master)/config/state_machine_params.yaml" \
  -p mode:=timetrials -r /local_waypoints:=/state_machine/local_waypoints
python3 ~/forza_ws/mppi_planner/ros_node.py --cpp-pp --race-stack ~/forza_ws/race_stack --samples 0
ros2 launch controller_cpp controller_launch.xml mode:=PP racecar_version:=NUC2 LU_table:=SIM_linear
```

**TLN 예외상황 대응**: [tln_planner/README.md](tln_planner/README.md)를 참고합니다.

**실습실 PC 평가**: 후보 컨트롤러(`#11_pp_tracking_mppi_safety`, `#13_learned_controller`)를 GT 없는 측위로 평가 형식대로 돌리는 방법은 [lab/README.md](lab/README.md)를 참고합니다.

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
