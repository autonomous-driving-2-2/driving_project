# driving_project

F1TENTH MPPI 기반 로컬 플래너 작업 공간입니다.

## 폴더 구성

이 저장소를 `forza_ws`로 받고, 그 안에 `race_stack`을 따로 받아 빌드해야 합니다.

```
forza_ws/
├── race_stack/          # 시뮬레이터·제어 스택 (별도 저장소, 이 저장소에는 없음)
├── mppi_planner/        # 실행용 MPPI 플래너 (checkpoint.pt 포함)
├── mppi_base_planner/   # 플래너 학습·평가 코드
├── step_mppi_f1tenth/   # Step-MPPI 구현
├── tuning/              # 파라미터 튜닝 도구
└── tln_planner/         # MPPI 예측 필터·TLN 예외상황 대응 (양진우)
```

```bash
git clone https://github.com/autonomous-driving-2-2/driving_project.git forza_ws
cd forza_ws
git clone https://github.com/jimin1203/misys-forza-2026.git race_stack
```

- 코드에 `/home/misys/forza_ws` 경로가 들어 있습니다. 위치가 다르면 `mppi_planner/config.yaml`의 `race_stack` 경로를 수정하세요.
- 학습 결과(`runs/`)는 올리지 않습니다.

## Base MPPI + 기본 Python PP 실행

먼저 각 터미널에서 환경을 불러옵니다.

```bash
source /opt/ros/humble/setup.bash
source /home/misys/forza_ws/race_stack/install/setup.bash
```

그다음 터미널 세 개에서 각각 실행합니다.

```bash
# 터미널 1: 시뮬레이터 + 위치추정 (forza RViz가 같이 뜸)
ros2 launch stack_master base_system_launch.xml map_name:=hyhall12 pose_source:=gt

# 터미널 2: 장애물 + 랩 기록
ros2 launch race_manager race_manager_launch.xml map_name:=hyhall12 seed:=2026 num_obstacles:=9 plot:=true

# 터미널 3: planner
cd /home/misys/forza_ws/mppi_planner
python3 ros_node.py
```


## TLN 예외상황 대응

`tln_planner/`에서 MPPI 명령의 충돌 위험을 확인하고 TLN 등 대안 명령을 선택합니다. 실행 방법과 평가 범위는 [tln_planner/README.md](tln_planner/README.md)에 정리했습니다. 기존 MPPI/TLN 가중치는 유지하며, 이 노드를 사용할 때는 다른 `/drive` 발행 제어기를 함께 실행하지 않습니다.

## Base MPPI + 튜닝한 C++ PP 실행

이 모드에서는 Base MPPI가 `/local_waypoints`에 경로와 목표 속도를 보내고, C++ PP가 전방 곡률을 반영해 속도와 조향각을 계산한 뒤 `/drive`를 발행합니다.

### 최초 한 번 · PP 패치 적용과 빌드

시뮬레이터를 실행할 컨테이너 안에서 진행합니다. 아래 예시는 팀 저장소가 `~/forza_ws`에 있고 기존 ROS 2 스택이 빌드된 환경을 기준으로 합니다. 팀 저장소를 다른 위치에 받았다면 경로를 그에 맞게 바꾸세요.

```bash
cd ~/forza_ws
git switch '#7_connect_cpp_pp'
cd race_stack
git apply --check ../patches/cpp_pp.patch && git apply ../patches/cpp_pp.patch
```

패치 기준은 `race_stack` 커밋 `bfba899`입니다. 이미 적용했는지는 `git apply --reverse --check ../patches/cpp_pp.patch`로 확인할 수 있습니다. 이 명령이 성공하면 빌드로 넘어갑니다. 패치에는 PP 소스, NUC2 파라미터, `hyhall12` 맵 속도 배율(`global_limit: 1.0`)이 포함됩니다. 같은 맵을 사용하는 다른 실행 모드에도 이 배율이 적용됩니다.

```bash
source /opt/ros/humble/setup.bash
source ~/forza_ws/race_stack/install/setup.bash
cd ~/forza_ws/race_stack
colcon build --packages-select controller_cpp stack_master --symlink-install
```

### 주행 · 터미널 5개

기존 주행을 종료한 뒤 각 터미널에서 위의 두 `source` 명령을 실행합니다. 터미널 1과 2는 기존 MPPI 실행과 같고, 터미널 3부터 상태 머신, MPPI, C++ PP를 각각 시작합니다.

```bash
# 터미널 1 · 시뮬레이터와 GT 위치추정
ros2 launch stack_master base_system_launch.xml map_name:=hyhall12 pose_source:=gt

# 터미널 2 · 장애물과 랩 기록 (기존 경로와 무장애물 비교 시 num_obstacles:=0)
ros2 launch race_manager race_manager_launch.xml map_name:=hyhall12 seed:=2026 num_obstacles:=9 plot:=true

# 터미널 3 · C++ PP에 상태와 파라미터 제공. 상태 머신 자체 경로는 별도 토픽으로 보냄
ros2 run state_machine state_machine --ros-args -r __node:=state_machine \
  --params-file "$(ros2 pkg prefix --share stack_master)/config/state_machine_params.yaml" \
  -p mode:=timetrials -r /local_waypoints:=/state_machine/local_waypoints

# 터미널 4 · Base MPPI 경로와 점별 목표 속도 발행
cd ~/forza_ws/mppi_planner
python3 ros_node.py --cpp-pp --race-stack ../race_stack --samples 0

# 터미널 5 · C++ PP로 경로 추종
ros2 launch controller_cpp controller_launch.xml mode:=PP racecar_version:=NUC2 LU_table:=SIM_linear
```

### 연결 확인

환경을 불러온 터미널에서 발행자(`PUBLISHER`)와 컨트롤러 모드를 확인합니다.

| 명령 | 기대 결과 |
|---|---|
| `ros2 topic info /local_waypoints --verbose` | 발행자 1개, 노드 이름 `mppi_planner` |
| `ros2 topic info /drive --verbose` | 발행자 1개, 노드 이름 `controller` |
| `ros2 param get /controller mode` | `PP` |

RViz에서 **Add → By topic → /mppi_planner/markers → MarkerArray**를 선택하면 `plan`에 MPPI의 최종 경로가 표시됩니다.


## Berlin + C++ MPPI 컨트롤러

이 브랜치는 학습 모델의 경로에 차량 방향·회전 반경·차체 충돌 검사를 적용하고,
필요하면 전진 전용 경로 탐색으로 대체합니다. C++ MPPI가 경로 곡률과 제동 거리를 보고
속도를 재계산하며, 음수 속도 명령을 내보내지 않습니다. 기존 학습 체크포인트는 유지합니다.

`race_stack/`은 별도 저장소이므로 새 컨트롤러는 `patches/controller_mppi.patch`로 공유합니다.
Berlin 지도와 기준경로는 `maps/berlin/`에 포함했습니다. 팀 저장소 루트에서 최초 한 번 적용합니다.
패치 기준은 `race_stack` 커밋 `bfba899`이며, 기존 C++ PP 패치와 별도로 적용할 수 있습니다.

```bash
git -C race_stack apply --check ../patches/controller_mppi.patch
git -C race_stack apply ../patches/controller_mppi.patch
cp -a maps/berlin race_stack/stack_master/maps/
source /opt/ros/humble/setup.bash
source race_stack/install/setup.bash
cd race_stack
colcon build --packages-select controller_cpp stack_master --symlink-install
source install/setup.bash
```

PNG 지도 로딩을 위해 `libpng-dev`가 필요합니다. 이미 패치가 적용돼 있다면
`git -C race_stack apply --reverse --check ../patches/controller_mppi.patch`로 확인하고 다시 적용하지 않습니다.

실제 테스트 컨테이너(`cool_gould`, 이미지 `misys:forza_full`)의 **터미널 4개 실행 방법**은
[controller_changes/RUN_COMMANDS.txt](controller_changes/RUN_COMMANDS.txt)에 있습니다.
다른 설치에서는 해당 파일의 컨테이너 이름과 `/home/misys/team_pp_test` 경로를 자신의 환경에 맞춥니다.
`--cpp-pp`는 경로를 외부 컨트롤러로 전달하는 기존 옵션 이름이며, 이 모드의 실제 제어기는 C++ MPPI입니다.

### 레이스라인 기반 회피 제어기 (#9)

C++ MPPI가 학습 플래너의 짧은 경로 대신 전역 레이스라인(`/global_waypoints`)을 직접 따라갑니다.
장애물이 레이스라인을 막을 때만 라이다·맵으로 15 m 앞까지 횡방향 회피 경로를 만듭니다
(`raceline_avoider.hpp`, 동적계획법). 회피 경로를 찾지 못한 상태가 1.5초 이어지면 학습 플래너 경로로 넘어갑니다.

- 장애물 없는 구간은 레이스라인 그대로 → 직선 좌우 흔들림 제거
- 차폭 반영 충돌 반경 0.17 m (시뮬레이터 차폭 0.31 m)
- 라이다 사각지대 대비: 벽이 아닌 스캔 점을 맵 좌표로 3초 기억
- 스캔과 같은 시각의 자세로 장애물 좌표 변환
- 정확한 유클리드 거리변환으로 벽 거리 계산 (좁은 강제 통과 구간 인식)
- 회피 경로의 곡률·차체 방향 검사, 막힌 틈 앞에서 감속
- 충돌 위험 시 여유가 큰 쪽으로 조향하며 제동, 후진 명령 없음

기본 설정(`mppi_controller_launch.xml`): 최고속도 8 m/s, 횡가속도 7.5 m/s², 가속 7 m/s², 제동 6 m/s², 조향 속도 3 rad/s.

검증(Berlin, 장애물 9개 요청, seed 2026·7·42·100·5, 각 130초): 충돌 0, 첫 랩 제외 30랩 평균 15.36초,
최단 11.75초 (기존 20~25초). 좁은 연속 장애물 구간에서 가끔 정차해 시간을 잃는 문제가 남아 있습니다
(seed 2026 한 랩 39.8초, seed 5 마지막 랩 정차). 최고속도 9 m/s·횡가속도 8은 정차가 늘어 채택하지 않았습니다.

이전 버전 패치를 이미 적용했다면 아래처럼 되돌린 뒤 새 패치를 적용합니다.

```bash
cd race_stack
git checkout bfba899 -- controller_cpp/CMakeLists.txt controller_cpp/package.xml
rm -f controller_cpp/include/mppi_tracker.hpp controller_cpp/include/clearance_grid.hpp \
      controller_cpp/src/mppi_controller_node.cpp controller_cpp/launch/mppi_controller_launch.xml
git apply ../patches/controller_mppi.patch
```

수정 이유와 한계는 [변경 기록](controller_changes/CHANGELOG.txt), 시험별 설정과 결과는
[실험 요약](controller_changes/kinematic_results.json)을 참고하세요.
원본 로그·텔레메트리·시험별 소스 복제본은 로컬 `controller_changes/results/`에 보관하며 Git에서는 제외합니다.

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
