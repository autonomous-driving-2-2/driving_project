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

## MPPI 실행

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
