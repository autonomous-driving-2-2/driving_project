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

`race_stack`은 별도 저장소라서 컨트롤러 변경은 `patches/controller_mppi.patch`로 공유합니다.
패치 기준은 `race_stack` 커밋 `bfba899`입니다. PNG 지도 로딩을 위해 `libpng-dev`가 필요합니다.

```bash
cd ~/forza_ws
git -C race_stack apply --check ../patches/controller_mppi.patch
git -C race_stack apply ../patches/controller_mppi.patch
cp -a maps/berlin race_stack/stack_master/maps/
source /opt/ros/humble/setup.bash
source race_stack/install/setup.bash
cd race_stack
colcon build --packages-select controller_cpp stack_master --symlink-install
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

## 주행 · 터미널 3개

각 터미널에서 먼저 환경을 불러옵니다.

```bash
source /opt/ros/humble/setup.bash
source ~/forza_ws/race_stack/install/setup.bash
export ROS_DOMAIN_ID=89 ROS_LOCALHOST_ONLY=1   # 다른 주행과 토픽이 섞이지 않게 분리
```

```bash
# 터미널 1 · 시뮬레이터, RViz, 측위(파티클 필터 + EKF, #12 `pf_localization.patch`)
ros2 launch stack_master base_system_launch.xml map_name:=berlin

# 터미널 2 · 장애물과 랩 기록 (터미널 1이 뜬 뒤)
ros2 launch race_manager race_manager_launch.xml map_name:=berlin seed:=2026 num_obstacles:=5 plot:=true

# 터미널 3 · C++ MPPI 컨트롤러 (플래너 내장, 앞의 노드가 뜬 뒤)
ros2 launch controller_cpp mppi_controller_launch.xml map_name:=berlin
```

- 정지할 때는 터미널 3 → 2 → 1 순서로 Ctrl+C 합니다.
- 별도 플래너 노드(`mppi_planner/ros_node.py`)는 띄우지 않습니다. 경로는 컨트롤러 안의 플래너 하나만 만듭니다.
- 측위 패치가 필요합니다: `git -C race_stack apply ../patches/pf_localization.patch` 후 빌드(`python3-scipy` 필요). 컨트롤러는 측위 결과 `/car_state/odom`을 읽습니다. GT 비교 실험만 `pose_source:=gt`와 `odom_topic:=/car_state/odom_GT`를 줍니다.
- WSL에서는 약 33초마다 시뮬레이터가 0.8초 멈추며(WSL 시계), 그 직후 측위가 흔들릴 수 있습니다. WSL 클럭 소스를 `hyperv_clocksource_tsc_page`로 바꾸는 것을 권장합니다.
- `/drive`를 발행하는 다른 컨트롤러를 같은 도메인에서 함께 실행하지 않습니다.
- 랩 기록은 터미널 2를 실행한 폴더의 `race_result/`에 저장됩니다.

### 연결 확인

| 명령 | 기대 결과 |
|---|---|
| `ros2 topic info /drive --verbose` | 발행자 1개, `mppi_controller` |

RViz에서 **Add → By topic**으로 `/mppi_controller/reference`(따라가는 경로), `/mppi_controller/prediction`(예측 궤적)을 추가하면 컨트롤러 동작을 볼 수 있습니다.

## 컨트롤러 동작

- 장애물이 없으면 전역 레이스라인(`/global_waypoints`)을 그대로 따라갑니다. 그래서 직선에서 좌우로 흔들리지 않습니다.
- 라이다로 레이스라인 위 장애물이 보이면 15 m 앞까지 옆으로 비켜 가는 경로를 만듭니다(`raceline_avoider.hpp`). 이때 차체 충돌, 회전 반경, 보이지 않는 구간을 함께 검사합니다.
- 플래너는 컨트롤러 안의 하나뿐입니다. 회피 경로를 잠깐 못 찾으면 직전 경로를 따라 돌면서 제동합니다(`hold_on_last_plan`). 0.5초 넘게 못 찾고 차가 멈춰 있으면 레이스라인 쪽 4 m 경로를 1.5 m/s로 주어 빠져나옵니다(`creep_recovery`). 레이스라인에서 1.5 m 넘게 벗어났으면 레이스라인으로 직선 합류합니다. 예전처럼 1.5초 뒤 Base MPPI 플래너 경로로 넘어가려면 `planner_fallback:=true`를 주고 터미널을 하나 더 열어 `python3 ~/forza_ws/mppi_planner/ros_node.py --cpp-pp --race-stack ~/forza_ws/race_stack --samples 0`을 실행합니다.
- 차폭에 맞춘 충돌 반경(0.17 m)을 씁니다. 라이다 사각지대의 장애물은 3초 동안 기억합니다.
- 충돌 위험이 생기면 여유가 큰 쪽으로 조향하며 제동합니다. 후진 명령은 내보내지 않습니다.
- 장애물이 멀 때는 레이스라인 근처에 머물다가 가능한 한 늦게 비켜 갑니다(`late_gain`, `late_distance`). 차가 실제로 한쪽으로 0.1 m 이상 나가기 전까지는 새 정보를 보고 반대쪽으로 바꿀 수 있습니다. 대신 좌우로 오락가락하지 않도록 약한 히스테리시스를 둡니다.
- 시뮬레이터가 잠시 멈추면(모든 입력이 동시에 끊김) 정지 명령이나 초기화 없이 그대로 기다립니다. 장애물 기억 시간은 시뮬레이션 시간으로 셉니다.
- 라이다 스캔은 스캔과 같은 순간의 차 위치로 지도 좌표에 올립니다(`odom_pose_for_scan`). map 좌표 오도메트리(`/car_state/odom_GT`)는 스캔과 시각이 같지만, `/car_state/pose`는 평균 약 19 ms 어긋납니다. 어긋난 위치로 투영하면 벽 점이 빈 공간에 가짜 장애물로 나타나 좁은 통로를 막았습니다.
- 같은 순간의 위치가 스캔보다 약 10 ms 늦게 들어오므로, 그 사이 차가 움직인 만큼 속도와 회전 속도로 보정합니다(`extrapolate_scan_pose`). 가짜 장애물 점 비율이 25%에서 1%로 줄었습니다.
- 회피 경로의 속도를 정할 때 곡률은 0.8 m 구간으로 계산합니다(`raceline_curvature_window`). 경로를 칸으로 나눠 생기는 가짜 곡률 때문에 코너마다 감속하던 문제를 줄인 것입니다.
- 장애물 근처 통과 속도는 2.2 + 17 × (여유 − 0.18) m/s를 넘지 않게 합니다(`clearance_speed_base`, `clearance_speed_gain_avoid`).
- 안전한 움직임이 하나도 없다고 나오면, 차의 실제 감속 능력(9 m/s²)으로 한 번 더 계산해서 피할 길을 찾습니다(`emergency_braking`). 평소 판단은 6 m/s² 기준입니다.
- 조향각에 따른 속도 상한과 MPPI 횡가속 벌점은 타이어 미끄러짐을 포함한 단일 트랙 모델의 정상 선회로 계산합니다(`dynamic_steer_cap`).
- 감속 계획의 반응 지연은 0.05초입니다(`profile_lag`).
- 가속할 때는 0.05초 뒤 도달 속도를 상한과 비교합니다. 시뮬레이터 속도 제어가 비례 제어라서, 명령을 목표 속도로 막으면 가속이 끝 무렵 크게 줄어듭니다(`servo_lead`).
- 장애물 회피 경로는 장애물과 0.7 m 이상 떨어지는 쪽을 선호합니다(`avoid_soft_clearance`). 벽은 0.5 m입니다(`wall_soft_clearance`). 벽까지 0.7 m로 하면 장애물이 없는 구간에서도 레이스라인을 벗어나 느려집니다. 붙어서 지나가면 좁은 곳 감속이 걸려 오히려 느려집니다.
- 랩타임 측정 주의: 기록 시각이 가끔 약 1초 건너뛰어(시스템 시계), 그 랩이 약 1초 길게 기록됩니다. "(보정)" 값은 이 건너뜀을 뺀 값입니다.
- 드물게(약 90회 중 1번) 일부만 보이는 장애물에서 막히는 쪽을 골라 벽에 닿는 경우가 있습니다.
- **기본값 = 빠른 주행 조합(ALL2 + 코너한계 7.5 + 장애물 근처에서만 좁은 곳 감속).** MPPI 속도 제한을 함께 완화한 조합으로, 완주율보다 랩타임을 우선합니다.
  - `clearance_speed_obstacle_range` 1.0: 좁은 곳 감속(여유거리에 비례한 속도 상한)을 장애물 1 m 안에서만 적용합니다. 장애물을 비켜 달리다 벽에 가까워진 것만으로는 감속하지 않습니다. 측위 사용·장애물 5개·seed 40개: 중앙값 9.24 → 9.16초, 실패 10 → 12(헤어핀 멈춤 +3).
  - `max_lat_acc` 7.5: seed 2026 라이브 20바퀴 무충돌, 중앙값 약 9.17초(최고 8.36초). seed 40개 검증은 아직 하지 않았습니다. 이전 값으로 돌리려면 `max_lat_acc:=7.0 clearance_speed_obstacle_range:=0.0`.
  - 설정: `steer_cap_off` true, `lat_penalty_ratio` 1.5, `protection_gain` 0, `speed_preview` 0.2, `samples` 1024, `steer_noise` 0.04, `seed_speed_gain` 4, `open_end` true, `max_lat_acc` 7.5, `clearance_speed_obstacle_range` 1.0
  - 장애물 5개(대회 조건), seed 40개: 중앙값 9.15초, 충돌 1, 멈춤 16. 멈춤은 거의 전부 s≈24 m 헤어핀입니다.
  - 안전 우선 설정(이전 기본값)으로 돌리려면: `steer_cap_off:=false lat_penalty_ratio:=1.0 protection_gain:=2.5 speed_preview:=0.0 samples:=256 steer_noise:=0.16 seed_speed_gain:=2.0 open_end:=false max_lat_acc:=7.75` → 10.86초, 충돌 1, 멈춤 6
  - 장애물 없는 랩은 약 8.4초입니다. 장애물 9개에서는 충돌이 늘어납니다.
- 알려진 문제: 장애물과 대각선 벽 사이 좁은 틈(s≈15 m)에서 드물게 벽에 닿습니다(검증한 seed 39개 중 1번). 첫 랩에서 멈추는 경우가 있습니다.
- 멈춤 대부분은 s≈24 m 헤어핀에서 납니다. 바깥으로만 지나갈 수 있는 장애물이 보이는 거리 2~3 m 안에 있을 때입니다(seed 301~320에서 20개 중 6개, 다른 seed 20개에서는 1개).
- 실험 파라미터(기본값 꺼짐): `anchor_tolerance`/`anchor_obstacle_range`(장애물이 없을 때 직전 경로에서 시작), `avoid_max_curvature`, `tight_curve_speed`, `command_delay`, `seed_speed_gain`·`open_end`·`steer_noise`(MPPI 보수성 완화, 함께 켜면 약 0.5초 빠르지만 seed 40개 중 충돌 1), `astar_fallback`(지도 기반 비상 탐색), `detour_lateral_acc`, `creep_precise`(멈춤 탈출 시 차체 직사각형으로 재시도), `blind_kappa`(급커브·짧은 시야 감속), `avoid_w_offset`/`avoid_w_previous`(플래너 가중치).
- 헤어핀 실험 옵션(기본값 꺼짐, 효과가 작아 채택하지 않음): `tight_kappa`/`tight_speed`/`tight_ahead`(급커브 감속), `tight_obstacle_range`(장애물이 있을 때만 감속), `w_sight`(가시거리가 긴 위치 선호), `steer_noise_tight`(급커브에서만 조향 잡음 확대, seed 11개에서 충돌 감소), `race_memory`(본 장애물 기억 — 시뮬레이터는 바퀴마다 장애물을 다시 놓으므로 쓰면 안 됨).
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
