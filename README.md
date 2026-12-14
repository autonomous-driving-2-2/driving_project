# driving_project — F1TENTH 자율주행 (MPPI 학습 플래너 + GT 없는 측위 + 학습 컨트롤러)

팀원: 김민호, 최영진, 양진우

코드는 모두 `~/forza_ws`에 있습니다. 아래 표에 나오는 상대 경로(`controller/...`, `mppi_base_planner/...` 등)는 `~/forza_ws` 기준입니다. 단, `race_stack/...`은 `~/forza_ws/race_stack`, 측위 overlay 패키지 표의 경로는 `~/gtfree_ws/src` 기준입니다.

## 목차

1. [레이스 스택 사용법](#레이스-스택-사용법) — "[레이스 스택 사용법]"
2. [변경 사항들](#변경-사항들) — "[변경 사항들]"
3. [내부 조사가 요구되는 파일들](#내부-조사가-요구되는-파일들) — "[내부 조사가 요구되는 파일들]"

## 최종 구성

주행할 때 Ground Truth(시뮬레이터의 참 위치·속도)는 쓰지 않습니다.
플래너와 컨트롤러는 각각 하나뿐입니다.

| 파트 | 하는 일 | 입력 → 출력 | 코드 | 담당 |
|---|---|---|---|---|
| 플래너 | 신경망이 경로 분포를 내고, MPPI가 128개 후보 경로 중 가장 좋은 경로를 고름 | 라이다 `/scan`, 위치 `/car_state/pose` → `/local_waypoints` | `mppi_base_planner/` | 김민호 |
| 측위 | 파티클 필터(라이다-지도 정합) + 구동 명령 기반 속도 추정 + EKF(IMU yaw rate) | `/scan`, `/drive`, IMU → `/car_state/pose`, `/car_state/odom` | `localization/pf_localization.patch` | 양진우 |
| 컨트롤러 | 학습된 신경망(student)이 플래너 경로를 따라가며 조향·속도를 냄 | `/scan`, IMU, `/local_waypoints` → `/drive` | `controller/learned/student_node.py` + `share_student/student_rl_g7_a15.pt` | 김민호 (모방학습·PPO), 최영진 (격자 지도 보상 RL 미세조정 → g7) |

---

## 레이스 스택 사용법

**"[레이스 스택 사용법]"**

### 읽는 법

- 회색 상자 안의 명령을 **한 줄씩 그대로 복사**해서 터미널에 붙여넣고 Enter를 누릅니다.
- 모든 명령은 필요한 환경 설정(`source ...`)을 스크립트 안에서 직접 합니다. 따로 설정할 것은 없습니다.
- 이 도커 이미지에는 학습이 끝난 모델이 이미 들어 있습니다. **실행만 하려면 [3. 실행](#3-실행)으로 바로 가면 됩니다.**
  [2. 학습](#2-학습)은 모델을 처음부터 다시 만드는 방법입니다(GPU 필요, 몇 시간 걸림).

### 0. 컨테이너와 터미널 열기

호스트(우분투, 사용자 uid 1000)에서 수업 때 받은 `dkrun.sh`로 컨테이너를 띄웁니다. 화면(rviz)은 호스트 X 화면에 바로 뜹니다.

```bash
xhost +local:
```

```bash
bash dkrun.sh misys:final_demo
```

- 제출 이미지는 `misys:final_demo`입니다. 강사 배포 이미지 `misys:forza_full`에서 시작하려면 컨테이너 안에서 먼저 아래 [자동 설치](#자동-설치-install_final_demosh)를 실행하면 같은 상태가 됩니다.
- 터미널을 더 열려면 호스트에서 `docker exec -it $(docker ps -q | head -n 1) bash`를 입력합니다.

컨테이너 안의 터미널(사용자 `misys`, 홈 `/home/misys`)에서 아래 명령을 모두 입력합니다.

### 1. 준비 (처음 한 번)

```bash
bash ~/forza_ws/tools/setup_gtfree_overlay.sh
```

- 이 명령이 하는 일
  - 베를린 지도를 race_stack 지도 폴더에 추가합니다. 이미 있으면 건너뜁니다.
  - GT 없는 측위 코드를 빌드합니다(`~/gtfree_ws`). 이미 있으면 건너뜁니다.
- 이 이미지에서는 둘 다 이미 되어 있어서 아래처럼 나오면 정상입니다.
  ```
  지도 berlin: 이미 있음
  GT 없는 측위 overlay: 이미 있음 (/home/misys/gtfree_ws). ...
  ```

### 2. 학습

학습은 세 단계이고, 앞 단계 결과가 다음 단계의 입력입니다.

| 단계 | 결과물 | 담당 |
|---|---|---|
| 2-1. 플래너 학습 | `mppi_base_planner/checkpoint.pt` | 김민호 |
| 2-2. 컨트롤러 1단계: teacher → DAgger → PPO | `student_pr11b_a18` (g 시리즈의 출발 모델) | 김민호 |
| 2-3. 컨트롤러 2단계: 격자 지도 보상 RL 미세조정 | `share_student/student_rl_g7_a15.pt` (최종) | 최영진 |

학습 결과를 저장소의 모델 파일에 덮어쓰지 않아도 됩니다. [3-3](#3-3-직접-학습한-모델로-실행)처럼 실행할 때 경로만 넘기면 됩니다.

#### 2-1. 플래너 학습 (김민호)

```bash
cd ~/forza_ws/mppi_base_planner
~/venvs/torch_gpu/gpy train.py --config configs/train_t227.yaml --run my_planner
```

- `~/venvs/torch_gpu/gpy`는 GPU용 PyTorch가 들어 있는 파이썬입니다.
- 방식은 teacher-MPPI 자기 증류입니다.
  1. 상태마다 지금 모델의 경로 분포 주위에서 256개 경로를 샘플링하고 cost로 채점합니다.
  2. 그 가중평균(teacher)을 모델의 평균·분산이 따라가도록 학습합니다.
  3. 500회마다 gym에서 실제로 주행해 학습 상태를 갱신합니다.
- 500회마다 `runs/my_planner/ckpt_XXXXXX.pt`가 저장됩니다. 9000회까지 학습하며, 제출한 `checkpoint.pt`는 이 설정의 7000회째(`ckpt_007000.pt`)입니다.
- 학습한 플래너를 gym에서 평가하려면:
  ```bash
  cd ~/forza_ws/mppi_base_planner
  python3 evaluate.py --ckpt runs/my_planner/ckpt_007000.pt --map berlin --obstacles 5 --seeds 2026 7 --laps 5 --latency 15 5 --act-delay 15 --pp-jitter 0.45 --start-back 0.5
  ```

#### 2-2. 컨트롤러 1단계: teacher → DAgger → PPO (김민호)

```bash
cd ~/forza_ws/controller/learned
GPY=~/venvs/torch_gpu/gpy bash scripts/train_all.sh 11b
```

이 명령 하나가 아래 순서를 모두 합니다.

1. **teacher**: 특권 정보(참 상태)를 쓰는 제어 MPPI가 플래너 경로를 따라 주행하며 라벨을 기록합니다.
2. **DAgger 6회**: student가 라이다, IMU, 최근 명령, 플래너 경로만 보고 teacher를 따라 하도록 학습합니다.
3. **48개 seed 평가**: 가장 좋은 student를 고릅니다.
4. **PPO 36회**: CleanRL 방식으로 미세조정합니다.
5. **48개 seed 평가**: 결과 표를 만듭니다.

결과는 `runs/pr11b/a12.pt … a36.pt`이고, 평가 표는 `runs/e2_11b.txt`입니다. 2-3 단계의 출발 모델로 `runs/pr11b/a18.pt`를 씁니다.

#### 2-3. 컨트롤러 2단계: 격자 지도 보상 RL 미세조정 (최영진)

- **보상**: 지도와 장애물로 만든 격자 거리장(`mppi_base_planner/grid_reward.py`)에서 계산합니다. 안전한 경로를 따라갈 때의 추종 오차, 차체 여유, 미끄럼, 정지에 벌점을 줍니다.
- **학습 중 외란**: 강제 정지, 장애물을 관통하는 경로, 좌우로 흔들리는 경로를 넣습니다.
- **컨트롤러 입력**: 1단계와 같습니다.

g7은 앞 모델에서 이어서 학습한 모델이라, 처음부터 만들려면 아래 순서를 차례로 거칩니다.

| 모델 | 출발 모델 | 스크립트 | 반복 | 추가 내용 |
|---|---|---|---|---|
| g2 | a18 (2-2 결과) | `rl_grid/rl_loop.sh` | 12 | 격자 보상 + 강제 정지 외란 |
| g3 | a18 | `rl_grid/rl_loop.sh` | 12 | g2 + 정지 벌점 (`--w-stop 0.1`) |
| g4 (미채택) | g3 | `rl_grid/rl_loop2.sh` | (작성 필요) | 실패 seed 재학습 + 지연·마찰 무작위화. 개선이 없어 쓰지 않음 |
| g5 | (작성 필요) | (작성 필요) | 12 | 장애물 관통 경로 외란 (`--path-perturb`) |
| g6 | g5 | (작성 필요) | 15 | 좌우 흔들림 경로 외란 (`--path-flip`) |
| g7 (최종) | g6 | `rl_grid/rl_loop3.sh` | 15 | ROS 출발 자세에서 학습 (`--start-pose`) + 미끄럼 벌점 (`--w-slip`) |

g2·g3 학습 명령:

```bash
cd ~/forza_ws/mppi_base_planner
INIT=../controller/learned/runs/pr11b/a18.pt COLLECT_EXTRA="--stop-perturb 0.003" bash rl_grid/rl_loop.sh g3 12 --w-trk 2.0 --w-marg 30.0 --marg0 0.2 --bc-coef 0.3 --w-stop 0.1
```

(g2는 같은 명령에서 `--w-stop 0.1`을 빼고 이름을 `g2`로 바꿉니다.)

g5 ~ g7 학습 명령:

> **(작성 필요: g5, g6, g7의 정확한 명령과 PPO 인자 — 최영진 확인)**

**마지막 단계만 다시 하기**: 제출한 g6 모델(`share_student/student_rl_g6_a15.pt`)에서 출발하면 g7 단계 하나만 돌리면 됩니다.

```bash
cd ~/forza_ws/mppi_base_planner
INIT=../share_student/student_rl_g6_a15.pt bash rl_grid/rl_loop3.sh g7 15 (작성 필요: PPO 인자)
```

결과는 `mppi_base_planner/runs/rl/<이름>/a<반복>.pt`(예: `runs/rl/g7/a15.pt`)이고, 3번마다 평가 결과가 `runs/rl/<이름>/progress.log`에 쌓입니다.

### 3. 실행

#### 3-1. 실행

(처음에 실행 안했다면)

```bash
bash ~/forza_ws/tools/setup_gtfree_overlay.sh
```

```bash
source ~/gtfree_ws/install/setup.bash
ros2 launch ~/forza_ws/forza_sim.launch.py
```

- `source` 한 줄이 ROS, race_stack, GT 없는 측위 작업 공간(`~/gtfree_ws`)을 모두 불러옵니다. 새 터미널마다 한 번 입력합니다.
- launch 파일 하나가 아래 다섯 가지를 차례로 띄웁니다. 필요한 인자는 모두 기본값으로 들어 있습니다.
  1. 시뮬레이터 + RViz + GT 없는 측위 (`pose_source:=pf odom_source:=model`)
  2. race_manager (장애물 배치, 랩 기록) — 6초 뒤
  3. 상태 머신 — 6초 뒤
  4. MPPI 플래너 — 8초 뒤
  5. 학습 컨트롤러 (student) — 8초 뒤
- 기본값: 베를린 지도, 장애물 4개, seed 2026, 플래너 `checkpoint.pt`, 컨트롤러 `student_rl_g7_a15.pt`
- 약 10초 뒤 RViz 창에서 차가 출발합니다.
- 같은 일을 하는 스크립트 `cd ~/forza_ws && bash run_sim.sh`도 있습니다. 이전에 띄운 것이 남아 있으면 먼저 꺼 주고, 로그를 `/tmp/forza_sim_logs/`에 파일로 남깁니다 (기본 장애물 5개).

#### 3-2. 다른 조건으로 실행

뒤에 `이름:=값`을 붙입니다.

```bash
ros2 launch ~/forza_ws/forza_sim.launch.py seed:=7
ros2 launch ~/forza_ws/forza_sim.launch.py seed:=7 num_obstacles:=5
ros2 launch ~/forza_ws/forza_sim.launch.py --show-args      # 인자 목록
```

| 값 | 뜻 | 기본 |
|---|---|---|
| `map` | 지도 이름 (`race_stack/stack_master/maps/` 안의 폴더 이름). 출발 자세(`sim.yaml`)는 베를린 기준이라 다른 지도는 출발 위치가 맞지 않을 수 있음 | `berlin` |
| `seed` | 장애물 배치 seed (-1 이면 매번 랜덤) | `2026` |
| `num_obstacles` | 한 바퀴 장애물 개수 | `4` |
| `planner_hz` | 플래너 주기 [Hz] (0 = 학습 주기 20 Hz) | `0` |
| `checkpoint` | 플래너 체크포인트 | `mppi_base_planner/checkpoint.pt` |
| `student` | 컨트롤러 체크포인트 | `share_student/student_rl_g7_a15.pt` |

터미널을 나눠 띄우려면 일부를 끕니다. 각 터미널에서 먼저 `source ~/gtfree_ws/install/setup.bash`를 입력합니다.

```bash
ros2 launch ~/forza_ws/forza_sim.launch.py with_race_manager:=false with_driver:=false   # 터미널 1: 시뮬레이터 + 측위
ros2 launch ~/forza_ws/forza_sim.launch.py with_sim:=false with_driver:=false            # 터미널 2: 장애물 + 기록 (seed:=, num_obstacles:= 는 여기에)
ros2 launch ~/forza_ws/forza_sim.launch.py with_sim:=false with_race_manager:=false      # 터미널 3: 상태 머신 + 플래너 + student
```

IMU 노이즈 시험(`IMU_NOISE=mid`)은 `run_sim.sh`에만 있습니다.

#### 3-3. 직접 학습한 모델로 실행

```bash
ros2 launch ~/forza_ws/forza_sim.launch.py checkpoint:=$HOME/forza_ws/mppi_base_planner/runs/my_planner/ckpt_007000.pt student:=$HOME/forza_ws/mppi_base_planner/runs/rl/g7/a15.pt
```

#### 3-4. 종료

실행한 터미널에서 **Ctrl + C**를 누르면 모두 꺼집니다. 다시 띄웠을 때 `RTPS_TRANSPORT_SHM Error`가 나오면 `rm -f /dev/shm/fastrtps_* /dev/shm/sem.fastrtps_*`를 한 번 실행합니다 (`run_sim.sh`는 이것을 자동으로 합니다).

#### 3-5. 결과 보기

- **RViz**: 플래너 경로를 보려면 **Add → By topic → `/mppi_planner/markers` → MarkerArray**를 고릅니다. 최종 경로(`plan`)와 후보 경로들이 보입니다.
- **랩 기록**: race_manager가 `~/forza_ws/race_result/race_result_<날짜_시간>.json`(그림 `.png`)에 저장합니다.
- **로그**: launch는 터미널에 바로 나옵니다. `run_sim.sh`는 `/tmp/forza_sim_logs/`에 남깁니다.

#### 3-6. 참고: launch 파일이 실제로 실행하는 명령

직접 입력할 필요는 없습니다. 무엇을 띄우는지 확인하는 용도입니다 (`run_sim.sh`도 같은 명령을 띄우고, 장애물 기본값만 5개).

```bash
source ~/gtfree_ws/install/setup.bash          # /opt/ros/humble → race_stack → GT 없는 측위 overlay 순서로 불러옴
ros2 launch stack_master base_system_launch.xml map_name:=berlin pose_source:=pf odom_source:=model     # 시뮬레이터 + RViz + 측위
ros2 launch race_manager race_manager_launch.xml map_name:=berlin seed:=2026 num_obstacles:=4 plot:=true
ros2 run state_machine state_machine --ros-args -r __node:=state_machine --params-file <stack_master>/config/state_machine_params.yaml -p mode:=timetrials -r /local_waypoints:=/state_machine/local_waypoints
cd ~/forza_ws/mppi_base_planner && python3 ros_node.py --map berlin --samples 0 --rate 0
cd ~/forza_ws/controller/learned && python3 student_node.py --imu-mode vr --checkpoint ~/forza_ws/share_student/student_rl_g7_a15.pt
```

---

## 변경 사항들

**"[변경 사항들]"** — 강사 배포 이미지 `misys:forza_full`과 비교해 팀이 추가하거나 수정한 것

### 자동 설치 (`install_final_demo.sh`)

아래 변경 사항 전부를 `misys:forza_full` 컨테이너에 설치하는 스크립트입니다. 설치하고 나면 `misys:final_demo`와 같은 상태가 됩니다. 팀 저장소는 GitHub(공개 저장소)에서 `.git`까지 받고, 스크립트를 만든 시점의 커밋으로 고정합니다. final_setting 5개 파일은 스크립트 맨 아래(`write_final_setting`)에 원문 그대로 들어 있습니다. 인터넷이 필요합니다 (GitHub, GPU PyTorch).

```bash
bash install_final_demo.sh
```

- `misys` 또는 root로 실행합니다. root로 실행하면 스스로 `misys`로 바꿔서 다시 실행합니다.
- 다시 실행해도 됩니다. 이미 된 단계는 건너뛰고, `~/forza_ws`가 예전 커밋이면 스크립트의 커밋으로 갱신합니다 (커밋 안 된 변경이 있으면 멈춤).
- 순서: ① `~/forza_ws`에 팀 저장소 ② race_stack에 final_setting 5개 ③ 베를린 지도 + `~/gtfree_ws` 빌드 ④ race_stack의 `stack_master`, `race_manager` 다시 빌드 ⑤ `~/venvs/torch_gpu` (PyTorch 2.11.0+cu128, 약 3 GB) ⑥ `~/`에 발표 자료 (GitHub Releases) ⑦ `~/README.md`, `~/git_commit_history.txt`, `~/install_final_demo.sh`
- 제출 이미지 `misys:final_demo`도 `misys:forza_full`에서 이 스크립트를 실행해서 만들었습니다.

### race_stack (`~/forza_ws/race_stack`)

팀이 race_stack 원본 파일을 고친 것은 없습니다. 팀이 추가한 것은 지도 폴더 하나이고, final_setting 5개 파일을 그대로 덮어썼습니다.

| 경로 | 변경 | 내용 |
|---|---|---|
| `race_stack/stack_master/maps/berlin/` | 추가 (팀) | 베를린 지도 (`berlin.png`, `berlin.yaml`, `global_waypoints.json`, `speed_scaling.yaml`; `berlin_orig.*`는 `berlin.*`와 내용이 같은 사본). 원본은 이 저장소의 `maps/berlin/` |
| `race_stack/stack_master/config/SIM/sim.yaml` | final_setting 적용 | 출발 자세: 베를린 s = 0 에서 0.5 m 뒤, 레이스라인 접선 방향 |
| `race_stack/utilities/nodes/race_manager/race_manager/scorer.py`, `obstacle_spawner.py`, `report.py`, `config/race_manager_params.yaml` | final_setting 적용 | 주행 세션 규칙 (충돌까지 한 세션, 세션 안에서만 best lap, 충돌 지점 s − 3 m 뒤로 옮겨야 새 세션), 180초 제한 |

### GT 없는 측위 작업 공간 (`~/gtfree_ws`, 새로 추가)

race_stack 원본 대신 아래 패키지를 복사해 와서 고친 뒤 따로 빌드했습니다. `source ~/gtfree_ws/install/setup.bash`로 race_stack 위에 이 작업 공간을 덮어서 씁니다 (`run_sim.sh`는 자동으로). 만드는 방법은 `tools/setup_gtfree_overlay.sh`에 있습니다.

| 패키지 | 바꾼 파일 | 내용 |
|---|---|---|
| `particle_filter` | `particle_filter/particle_filter.py`, `config/localize.yaml`, `package.xml` | 스캔-지도 정합으로 위치 보정, 레이스라인 기준 초기화, 측정 시각 맞추기, 조회표 레이캐스팅 |
| `state_estimation` | `state_estimation/drive_model_odom.py` (새 파일), `config/ekf_sim.yaml`, `launch/ekf_launch.py`, `setup.py`, `package.xml` | `odom_GT` 대신 구동 명령 + 모터 모델로 속도 추정, EKF는 IMU yaw rate만 융합, IMU 토픽 인자 |
| `stack_master` | `launch/base_system_launch.xml` | `odom_source` 인자 추가 |
| `frenet_odom_republisher` | `frenet_odom_republisher_node.py`, `launch/frenet_odom_republisher_launch.xml` | 측위 결과로 `/car_state/pose`, `/car_state/odom` 발행 |

패치 파일: `localization/pf_localization.patch`(양진우), `tools/ekf_imu_topic.patch`(김민호)

### 이 저장소 (`~/forza_ws`, race_stack 제외 전부 새로 추가)

| 폴더·파일 | 내용 | 최종 사용 |
|---|---|---|
| `mppi_base_planner/` | MPPI 학습 플래너: 모델, 샘플링·cost, 학습, gym 평가, ROS 노드, 체크포인트 | 사용 |
| `controller/learned/` | 학습 컨트롤러: teacher, student, DAgger, PPO, ROS 노드 | 사용 |
| `share_student/` | 학습된 컨트롤러 모델 (g2 ~ g7, 최종 g7) | 사용 (g7) |
| `controller/cpp_pp/` | race_stack C++ PP 수정 패치 + 이를 Python으로 옮긴 gym 버전 | 플래너 학습·gym 평가에만 사용 (ROS 주행에는 안 씀) |
| `localization/` | GT 없는 측위 패치 + 측위 시험 도구 | 패치 사용, 시험 도구는 개발용 |
| `maps/berlin/` | 베를린 지도 (`tools/setup_gtfree_overlay.sh`가 race_stack에 복사) | 사용 |
| `tools/` | 설치 스크립트, EKF IMU 토픽 패치, IMU 노이즈 시험 노드 | 사용 |
| `forza_sim.launch.py`, `run_sim.sh` | 전체 실행 (launch 파일 / 같은 일을 하는 스크립트) | 사용 |
| `not_used/` | 최종 코드에 포함되지 않은 다른 접근법들 ([아래](#최종-코드에-포함되지-않은-것-not_used)) | **사용 안 함** |

### 그 밖에 이미지에 추가한 것

| 경로 | 내용 |
|---|---|
| `~/venvs/torch_gpu/` | 학습용 GPU PyTorch(2.11.0+cu128) 가상환경. `~/venvs/torch_gpu/gpy`로 실행 |
| `~/README.md` | 이 문서 (`~/forza_ws/README.md`와 같음) |
| `~/install_final_demo.sh` | 위 자동 설치 스크립트 |
| `~/git_commit_history.txt` | `cd ~/forza_ws && git log --stat` 결과 |

---

## 내부 조사가 요구되는 파일들

**"[내부 조사가 요구되는 파일들]"**

- 팀원별 커밋 목록은 다음 명령으로 볼 수 있습니다.
  ```bash
  cd ~/forza_ws && git log --stat --author="forthecat"
  cd ~/forza_ws && git log --stat --author="choiyoungjin\|cyj"
  cd ~/forza_ws && git log --stat --author="sheepjinu"
  ```
- git 이름은 forthecat = 김민호, choiyoungjin·cyj = 최영진, sheepjinu = 양진우입니다.
- 김민호가 12-08에 폴더 구조를 정리하면서 다른 팀원의 코드를 옮긴 곳이 있습니다. 그런 곳은 `git blame`에 김민호로 나오므로, 함수 위에 원래 담당자를 적었습니다(아래 "함수별 담당 표시").

### 김민호 (forthecat)

| 파일 | 핵심 내용 | 최종 사용 |
|---|---|---|
| `mppi_base_planner/model.py` | CNN + MLP 신경망: 라이다, 최근 명령, 레이스라인 → 링별 경로 각도·속도 분포(평균, log σ) | 사용 |
| `mppi_base_planner/mppi_sampling.py` | 경로 cost (`PathCost`), 샘플링 노이즈 (iid, random walk, B-spline 혼합), 가중평균 | 사용 |
| `mppi_base_planner/gap_select.py` | 후보 경로를 장애물 좌/우 묶음으로 나눠 묶음별 최선 선택 (좌우 섞임 방지) | 사용 |
| `mppi_base_planner/planner.py` | Planner (계획 한 번), 좁은 틈 메우기 (`fill_narrow_gaps`), 설정·체크포인트 불러오기 (`path_to_waypoints`는 최영진) | 사용 |
| `mppi_base_planner/world.py`, `track.py` | 센서 → 모델 입력, 레이스라인 | 사용 |
| `mppi_base_planner/train.py`, `configs/train_t227.yaml` | teacher-MPPI 자기 증류 학습 | 사용 |
| `mppi_base_planner/closed_loop.py`, `evaluate.py`, `sim/` | gym 폐루프 평가 (ROS 타이밍 흉내), 장애물 배치 (race_manager 코드 사용) | 사용 (학습·평가) |
| `mppi_base_planner/ros_node.py`, `configs/drive.yaml`, `checkpoint.pt` | 플래너 ROS 노드, 주행 설정, 학습된 플래너 (`to_msg`, `on_drive`는 최영진) | 사용 |
| `mppi_base_planner/ppo_cleanrl.py` | 예전 위치의 PPO 진입점 (최영진 스크립트 호환) | 사용 (학습) |
| `controller/learned/teacher.py` | 제어 MPPI teacher (특권 정보, CPU/GPU 롤아웃) | 사용 (학습) |
| `controller/learned/student.py`, `train_student.py` | student 신경망, 입력 만들기 (IMU 흉내), 지도학습 | 사용 |
| `controller/learned/rollout.py` | teacher·student gym 주행, DAgger 라벨, PPO 수집 (#14 외란·격자 보상 기록은 최영진) | 사용 (학습) |
| `controller/learned/ppo_cleanrl.py` | CleanRL PPO를 student 구조와 오프라인 롤아웃에 맞게 바꿈 (출처·라이선스는 파일 머리말) | 사용 (학습) |
| `controller/learned/student_node.py` | 컨트롤러 ROS 노드 (`restart`는 최영진) | 사용 |
| `controller/learned/scripts/` | 1단계 학습 스크립트 (DAgger, PPO, 평가, 요약) | 사용 (학습) |
| `controller/cpp_pp/pp_port.py` | race_stack C++ PP (최영진 패치 포함)를 Python으로 옮긴 gym 버전 | 사용 (플래너 학습·평가) |
| `run_sim.sh`, `tools/` | 전체 실행, GT 없는 측위 설치, EKF IMU 토픽 패치, IMU 노이즈 시험 | 사용 |
| `mppi_base_planner/configs/train_hp.yaml` | 좁은 장애물 배치를 많이 넣는 플래너 학습 실험 | **최종 미포함** (제출 체크포인트는 `train_t227.yaml`로 학습) |

### 최영진 (choiyoungjin, cyj)

**최종 코드에 들어간 것**

| 파일 | 핵심 내용 | 최종 사용 |
|---|---|---|
| `mppi_base_planner/grid_reward.py` | 지도 + 장애물 상자로 격자 거리장(EDT) 만들기, 추종 오차·차체 여유·경로 안전(0/1) 보상 항목 계산 | 사용 (학습) |
| `mppi_base_planner/rl_grid/rl_loop.sh` | 격자 보상 PPO 미세조정 반복 (수집 24 seed → PPO 업데이트 → 3회마다 평가). g2, g3 | 사용 (학습) |
| `mppi_base_planner/rl_grid/rl_loop2.sh` | rl_loop + 실패 seed 재학습 + 지연·명령 지연·틱 흔들림·마찰 seed별 무작위화. g4 | 사용 (학습, g4는 미채택) |
| `mppi_base_planner/rl_grid/rl_loop3.sh` | rl_loop2 + 절반은 ROS 출발 자세에서 수집, 두 출발 방식으로 평가. g7 | 사용 (학습) |
| `mppi_base_planner/rl_grid/evalstu.sh` | student를 seed 여러 개로 병렬 평가 | 사용 (학습) |
| `mppi_base_planner/rl_grid/evsum.py` | evalstu 결과 요약 (랩타임, 충돌 수) | 사용 (학습) |
| `share_student/student_rl_g2_a12.pt`, `g3_a12`, `g5_a12`, `g6_a15`, `g7_a15` | RL 미세조정 모델 (최종 = `student_rl_g7_a15.pt`) | 사용 (g7) |
| `share_student/RUN.md` (#14 부분) | RL 미세조정 방법·기록 | 문서 |
| `controller/learned/student_node.py`의 `restart` 함수 | 정지 교착 때 조향 쪽 앞이 비어 있으면 1 m/s로 재출발, 직후 1초는 저속 제한 | 사용 |
| `controller/learned/rollout.py`의 `bad_path` 함수, `tick`의 강제 정지·격자 기록 부분 | 학습 외란: 장애물 관통 경로, 좌우 흔들림 경로, 강제 정지 (#14, 김민호가 옮김) | 사용 (학습) |
| `controller/learned/ppo_cleanrl.py`의 `w_trk`·`w_marg`·`w_slip`·`w_stop` 보상 항목 | 격자 추종 오차, 차체 여유, 미끄럼, 정지 벌점 (#14, 김민호가 옮김) | 사용 (학습) |
| `mppi_base_planner/closed_loop.py`의 `evaluate` 중 `start_pose` 처리 | ROS처럼 맵 원점 정지 출발, 첫 랩 = 출발선까지 + 한 바퀴 (#14, 김민호가 옮김) | 사용 (학습) |
| `mppi_base_planner/planner.py`의 `path_to_waypoints` 함수 | 플래너 경로 → 맵 좌표 웨이포인트 (곡률·헤딩 계산) (#7) | 사용 |
| `mppi_base_planner/ros_node.py`의 `to_msg`, `on_drive` 함수 | 웨이포인트 → `/local_waypoints` 메시지, `/drive` 명령 기록 (#7) | 사용 |
| `controller/cpp_pp/cpp_pp.patch` | race_stack C++ PP 수정·튜닝 (#7) | gym 버전(`pp_port.py`)의 원본으로 사용 |
| `maps/berlin/` (`berlin.png`, `berlin.yaml`, `global_waypoints.json`, `speed_scaling.yaml`) | 베를린 지도와 레이스라인 | 사용 |

**최종 코드에 포함되지 않은 것** (C++ MPPI 컨트롤러 접근법)

| 파일 | 핵심 내용 |
|---|---|
| `not_used/controller_mppi.patch` | race_stack `controller_cpp`에 C++ MPPI 컨트롤러 추가: `mppi_tracker.hpp`(경로 추종 MPPI), `raceline_avoider.hpp`(레이스라인 + 횡방향 DP 장애물 회피), `clearance_grid.hpp`(격자 거리장), `hybrid_astar.hpp`(A* 대체 경로), `mppi_controller_node.cpp`, launch 파일 |
| `not_used/mppi_planner/forward_lattice.py` | 전진 전용 곡률 격자 대체 경로 |
| `not_used/mppi_planner/kinematic_path.py` | 전방 헤딩 연결, 차체 쓸림 검사 |
| `not_used/mppi_planner/path_guard.py` | MPPI 출력 검증, 지도 기반 대체 경로 |
| `not_used/mppi_planner/tracking_speed.py` | 곡률 기반 속도 상한 (제동 예측, 가속 제한) |
| `not_used/controller_changes/run_comparison.py`, `run_native_comparison.py` | 컨트롤러 비교 주행 (Python / 컴파일한 C++) |
| `not_used/controller_changes/test_*.py`, `test_mppi_tracker.cpp` | 위 모듈 단위 시험 |
| `not_used/controller_changes/analyze_forward_snapshot.py`, `capture_forward_state.py`, `replay_stalled_input.py`, `plot_stall.py`, `validate_path_map.py` | 정지 상황 기록·재현·분석, 경로-지도 검증 |
| `not_used/controller_changes/CHANGELOG.txt`, `RUN_COMMANDS.txt`, `*_results.*`, `*_SHA256.*`, `planner_*.json`, `path_map_evidence.json` | 변경 기록, 실행 방법, 실험 결과, 검증용 해시 |

### 양진우 (sheepjinu)

**최종 코드에 들어간 것: GT 없는 측위** (`localization/pf_localization.patch`, `tools/setup_gtfree_overlay.sh`가 `~/gtfree_ws`에 적용)

| 패치 안의 파일 | 핵심 내용 | 최종 사용 |
|---|---|---|
| `particle_filter/particle_filter/particle_filter.py` | 스캔-지도 정합으로 PF 위치 보정, 첫 스캔으로 레이스라인 주변 초기화, 측정 시각 스탬프 + 외삽, 조회표 레이캐스팅(360 방향), 위치 상실 감시(watchdog), SynPF 센서·운동 모델 옵션 | 사용 |
| `particle_filter/config/localize.yaml`, `package.xml` | PF 파라미터, scipy 의존성 | 사용 |
| `state_estimation/state_estimation/drive_model_odom.py` (새 파일) | `odom_GT` 대신 `/drive` 명령 + 시뮬레이터 모터 모델로 속도 추정 | 사용 |
| `state_estimation/config/ekf_sim.yaml` | EKF가 IMU yaw rate만 융합 (방향은 안 씀), 속도 process noise | 사용 |
| `state_estimation/launch/ekf_launch.py`, `setup.py`, `package.xml` | `odom_source` (model / gt) 인자, 새 노드 등록 | 사용 |
| `utilities/nodes/frenet_odom_republisher/.../frenet_odom_republisher_node.py`, launch | 레이스라인 초기화 전에는 pose를 내지 않음, 측정 시각 기준 전방 예측, 소비자에게 도달한 pose 나이 보고 | 사용 |
| `stack_master/launch/base_system_launch.xml` | `odom_source` 인자 전달 | 사용 |

**측위 시험 도구** (`localization/`, 개발·검증용이고 최종 주행에는 쓰지 않음)

| 파일 | 핵심 내용 |
|---|---|
| `localization/record_loc_bag.sh` | 측위 A/B 시험용 센서 bag 기록 (GT 위치로 주행해서 추정기와 무관한 데이터) |
| `localization/replay_loc_bag.sh` | 같은 bag을 지도 서버·EKF·PF·republisher로 재생하고 위치 오차 채점 (설정끼리 직접 비교) |
| `localization/run_loc_test.sh` | 베를린에서 PF 위치로 주행하며 GT 대비 오차 기록, 노이즈 선택 |
| `localization/run_race_eval.sh` | 레이스 형식 평가 (장애물 수 × seed, 180초), PF 위치와 GT 위치 비교 표 |
| `localization/pose_error_recorder.py` | 주행 위치 vs GT 오차 기록, 위치 오차로 생기는 가짜 장애물 비율 채점 |
| `localization/velocity_error.py` | EKF 속도 vs 시뮬레이터 속도 오차, 시간 지연 |
| `localization/noise_relay.py` | 오도메트리·IMU에 노이즈 주입 (low / mid / high) |
| `localization/odom_glitch_relay.py` | 오도메트리 순간 점프 주입 (노트북 시뮬레이터 시간 어긋남 재현) |
| `localization/scan_obstacle_relay.py` | 재생 스캔에 지도에 없는 장애물을 레이캐스팅으로 추가 |
| `localization/kidnap_test.py` | 납치 로봇 시험: 틀린 위치를 주고 PF가 스스로 복구하는지 |

**최종 코드에 포함되지 않은 것**

| 파일 | 핵심 내용 |
|---|---|
| `not_used/lab/setup_lab.sh` | 실습실 PC 준비: 후보 컨트롤러 두 브랜치를 나란히 꺼내고 race_stack에 패치 적용·빌드 |
| `not_used/lab/run_lab.sh` | 두 후보 컨트롤러(C++ MPPI / 학습 컨트롤러)를 GT 없는 측위로 평가 형식대로 번갈아 주행, GT 토픽 구독 검사 |
| `not_used/lab/collision_reset.py` | 내구 시험용: 충돌·정지 시 출발 자세로 되돌려 주행 계속, 횟수 집계 |
| `not_used/lab/latency_probe.py` | 토픽 주기와 센서→명령 지연 측정 (scan→pose→path→drive) |
| `not_used/lab/README.md`, `results_1207/` | 실습실 평가 방법, 결과 |
| `not_used/mppi_noise/sampling.py` | 플래너 샘플링 노이즈: 링 간 실제 거리로 계산한 공간 LP / Laguerre 노이즈 (분산 맞춤) |
| `not_used/mppi_noise/quasi.py` | Sobol / Halton 저불일치 가우시안 샘플링 |
| `not_used/mppi_noise/proximal.py` | 이전 선택 경로를 링 위로 재투영 + 신경망을 약한 prior로 사용 (ProxPI 참고) |
| `not_used/mppi_noise/projection.py` | 곡률 제한 후보 투영 (pi-MPPI 참고) |
| `not_used/mppi_noise/controller_cost.py` | C++ PP가 받는 웨이포인트 곡률로 경로 평가 |
| `not_used/mppi_noise/experiments/build_native.py`, `native_controller.py`, `native_pp.cpp` | 팀 C++ PP를 따로 컴파일해 Python에서 호출 |
| `not_used/mppi_noise/experiments/screen_cpp.py`, `summarize.py`, `verify_ros_geometry.py` | MPPI + 컴파일한 C++ PP 시험 주행, 결과 정리, ROS 웨이포인트 변환 검증 |
| `not_used/mppi_noise/configs/*.yaml`, `tests/test_*.py` | 노이즈 설정 12개, 단위 시험 |
| `not_used/mppi_noise/README.md`, `analysis_2026-11-29.txt`, `evidence/` | 실험 방법, 분석, 수치 기록 |
| `tln_planner/` (커밋 `e95f4f6`, git 이력에만 있음) | TLN 예측 가드: `lidar_dynamic_guard.py`, `mppi_tln_guard_ros.py`, `mppi_tln_bridge.py`, `tln_policy.py`, `search_dynamic_racing.py`, `search_hybrid_racing.py`, `sim.py`, 평가 기록 `evaluation/` |

### 함수별 담당 표시

한 파일 안에서 함수마다 담당자가 다른 파일은 각 함수 위에 `# <함수 이름> 함수는 <이름> 담당` 주석을 달았습니다.

| 파일 | 김민호 외 담당 함수 |
|---|---|
| `mppi_base_planner/planner.py` | `path_to_waypoints` (최영진) |
| `mppi_base_planner/ros_node.py` | `to_msg`, `on_drive` (최영진) |
| `mppi_base_planner/closed_loop.py` | `evaluate`의 `start_pose` 부분 (최영진) |
| `controller/learned/student_node.py` | `restart` (최영진), `on_scan`·`tick`·`main`의 일부 (최영진) |
| `controller/learned/rollout.py` | `bad_path` (최영진), `tick`·`bind`·`main`의 일부 (최영진) |
| `controller/learned/ppo_cleanrl.py` | `Args`·`load_rollout`의 격자 보상 항목 (최영진), 나머지는 CleanRL 기반 오픈소스 사용 (김민호) |

### 최종 코드에 포함되지 않은 것 (`not_used/`)

팀 안에서 여러 접근법을 시도했고, 최종으로는 위 [최종 구성](#최종-구성)만 씁니다. 아래는 시도했지만 최종 코드에 들어가지 않은 결과물입니다.

| 경로 | 담당 | 내용 |
|---|---|---|
| `not_used/controller_changes/`, `not_used/controller_mppi.patch`, `not_used/mppi_planner/` | 최영진 | C++ MPPI 컨트롤러로 경로 추종 + 레이스라인 회피 (최종은 학습 컨트롤러 사용) |
| `not_used/mppi_noise/` | 양진우 | 플래너 샘플링 노이즈 개선 실험 |
| `not_used/lab/` | 양진우 | 실습실 PC 평가 스크립트 |
| `mppi_base_planner/configs/train_hp.yaml` | 김민호 | 좁은 배치 플래너 학습 실험 |

## 자체 평가 결과

**"[자체 평가 결과]"**

### 평가 조건

- 지도: 베를린 (`map:=berlin`)
- 주행 구성: 최종 구성 그대로입니다. 플래너는 `checkpoint.pt`, 컨트롤러는 `share_student/student_rl_g7_a15.pt`입니다.
- 측위: pose_source:=pf odom_source:=model
- 장애물: 1개, 3개, 5개 (`num_obstacles:=1`, `3`, `5`)
- 기록: race_manager 결과 화면

### 요약 (장애물 수별 10랩)

| 장애물 | 10랩 구간 | 최고 랩 [s] | 평균 [s] | 가장 느린 랩 [s] | 표준편차 [s] | 충돌 |
|---|---|---|---|---|---|---|
| 1개 | 1세션 1~10랩 | **7.17** | 7.37 | 7.59 | 0.12 | 0 |
| 3개 | 1세션 1~10랩 | 7.33 | 7.79 | 8.51 | 0.32 | 0 |
| 5개 | 1세션 1~10랩 | **7.43** | 7.83 | 8.25 | 0.26 | 0 |

- 전체 기록 중 최고 랩
  - 장애물 1개: **7.17 s**
  - 장애물 3개: **7.26 s**
  - 장애물 5개: **7.43 s**
- 장애물 3개의 7.26 s는 10랩 요약 구간 밖의 기록이라 위 표의 통계에는 넣지 않았습니다.
- 표준편차는 표본 표준편차입니다.
- 모든 랩에서 HITS(충돌)는 0입니다.

### 전체 랩타임 기록

단위는 초(s)입니다. 굵은 글씨는 각 세션의 최고 랩입니다.

#### 장애물 1개

| 세션 | 랩 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 세션 최고 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1~10 | 7.54 | 7.81 | 7.39 | 7.37 | 7.47 | 7.42 | **7.33** | 7.42 | 7.36 | 7.43 | 7.33 |

#### 장애물 3개

| 세션 | 랩 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 세션 최고 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1~10 | 7.99 | 7.97 | 7.85 | 7.78 | 8.51 | 7.64 | **7.33** | 7.59 | 7.54 | 7.69 | 7.33 |

#### 장애물 5개

| 세션 | 랩 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 세션 최고 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1~10 | 8.07 | 8.25 | 7.76 | 7.90 | 8.09 | 7.84 | **7.43** | 7.65 | 7.54 | 7.73 | 7.43 |

- 표의 1~10 열은 세션 안에서 몇 번째 랩인지를 뜻합니다. 실제 랩 번호는 "랩" 열에 적었습니다.
