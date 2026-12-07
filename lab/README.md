# 실습실 PC 평가 실행 (양진우)

두 후보 컨트롤러를 **GT 없는 측위**(PF 위치 + 구동 명령 속도, `#12_pf_scan_refine`)로 평가 형식대로 돌립니다.

| 이름 | 구성 | 코드 |
|---|---|---|
| `pp` | MPPI 플래너 + C++ MPPI 컨트롤러 | `#11_pp_tracking_mppi_safety` |
| `learned` | MPPI 플래너 + 학습 컨트롤러(student) | `#13_learned_controller` (`share_student/RUN.md`) |

두 브랜치의 코드는 `git worktree`로 `.lab/pp`, `.lab/learned`에 나란히 꺼내므로 `git switch` 없이 번갈아 돌립니다.
race_stack은 하나를 같이 씁니다(측위 패치 + `pp`의 `controller_mppi.patch`. `learned`는 C++ 컨트롤러를 쓰지 않음).

## 1. 준비 (처음 한 번)

```bash
cd ~/forza_ws
git fetch origin && git switch '#14_lab_run'
lab/setup_lab.sh
```

하는 일:
1. `.lab/pp`, `.lab/learned`에 두 브랜치를 꺼냄 (`PP_REF`, `LEARNED_REF`로 다른 커밋 지정 가능)
2. race_stack에서 패치가 건드리는 파일만 `bfba899`로 되돌리고 두 패치를 적용 (이전 상태는 `.lab/race_stack_before.tar.gz`에 백업)
3. **C++ 컨트롤러 launch의 `odom_topic`을 `/car_state/odom_GT` → `/car_state/odom`으로 바꿈.**
   `#11_pp_tracking_mppi_safety`의 launch 파일에 GT 속도가 고정돼 있어, 그대로 쓰면 평가 감점입니다.
4. Berlin 지도 복사, 의존성 확인(numpy, scipy, torch, yaml, PIL, numba, libpng-dev), 빌드

다시 실행해도 안전합니다. 인터넷이 없으면 `NO_FETCH=1 lab/setup_lab.sh`.

## 2. 평가 실행

```bash
lab/run_lab.sh                                  # pp·learned × 장애물 1/3/5 × seed 2026, 각 180초
lab/run_lab.sh lab/results/day1 "pp learned" "1 3 5" "2026 7 42"   # seed 3개
lab/run_lab.sh lab/results/one learned 5 2026 180                  # 한 판만
STUDENT=student_pr10b_a30.pt lab/run_lab.sh ...                    # 이전 학습 모델
NOVIZ=1 lab/run_lab.sh ...                                         # RViz 끄기
```

- 판마다 노드를 모두 띄우고 정해진 시간 뒤 모두 끕니다. 사람이 조작할 것은 없습니다.
- 같은 (장애물, seed)에서 `pp`와 `learned`를 번갈아 돌려 PC 상태 변화의 영향을 똑같이 받게 합니다.
- 판마다 20초 시점에 GT 토픽(`/car_state/odom_GT`, `/car_state/pose_GT`)의 구독자를 기록합니다.
  채점기(`race_manager`) 말고 구독자가 있으면 표에 `GT_USED`가 찍힙니다.
- 끝나면 표를 출력합니다. 결과 폴더: `<outdir>/<컨트롤러>_obs<N>_seed<S>/` (`race_result/*.json`, 노드 로그, `gt_check.txt`)

```
run                          laps clean_laps  best_lap collisions  gt
learned_obs3_seed2026           6          6     8.114          0  GT_FREE
pp_obs3_seed2026                0          0         -          1  GT_FREE
```
(노트북, 60초 시험 실행 예시. `clean_laps` = 충돌 전 연속 랩 수(최대 10), `best_lap` = 충돌 없는 완주 랩 중 최고)

## 2-1. 오래 돌리기: 충돌해도 계속 (예: 100바퀴)

```bash
RESET=100 lab/run_lab.sh lab/results/long learned 5 2026 1000     # 약 9초/바퀴 → 1000초
```

채점기는 충돌하면 차를 영구 정지시키고, 다시 움직이게 하는 일(`/initialpose`)은 운영자에게 맡깁니다.
`lab/collision_reset.py`가 그 운영자 역할을 합니다(시뮬레이터·race_manager 수정 없음, GT 토픽 사용 없음).

- 충돌(`/sim/collision`)하면 1초 뒤 시뮬레이터 시작 위치로 옮깁니다. 0.5초 뒤 같은 위치를 한 번 더 보냅니다.
  처음 보낼 때는 측위가 옮기기 전 스캔으로 위치를 잡아 1.3 m 어긋난 적이 있었기 때문입니다.
- 측위 속도가 10초 넘게 0.3 m/s 아래면(장애물 앞 멈춤) 똑같이 옮기고 따로 셉니다.
  장애물은 바퀴가 바뀔 때만 새로 놓이므로, 같은 바퀴에서 3번 연속 멈추면 경고합니다(다른 seed 권장).
- 옮긴 바퀴는 채점기가 무효 처리합니다. 표에는 전체 바퀴 수, 최고·중앙값 랩, 충돌 수, 멈춤 재시작 수가 나옵니다.
- 손으로 돌릴 때는 터미널 5에서 `cd <결과폴더> && python3 ~/forza_ws/lab/collision_reset.py --laps 100`.

## 2-2. 지연 시간 측정

```bash
LAT=1 lab/run_lab.sh lab/results/lat "pp learned" 5 2026 90        # 판마다 latency.json
python3 ~/forza_ws/lab/latency_probe.py --duration 60              # 손으로 돌릴 때 (주행 중 다른 터미널)
```

토픽별 발행 주기(Hz, 최대 간격)와 도착 지연, 그리고 한 제어 주기의 단계별 지연을 잽니다
(`scan->pose`, `pose->path`, `path->drive`, 라이다 샘플이 플래너·컨트롤러를 거쳐 명령이 되기까지 `path(scan)->drive`).
GT 토픽은 읽지 않고, 아무것도 발행하지 않습니다.

## 3. 손으로 한 판 보기 (터미널 4개)

`lab/setup_lab.sh` 뒤에 각 터미널에서 `source /opt/ros/humble/setup.bash; source ~/forza_ws/race_stack/install/setup.bash; export ROS_DOMAIN_ID=89 ROS_LOCALHOST_ONLY=1`.

```bash
# 1 · 시뮬레이터 + 측위 (기본값이 pf / model. pose_source:=gt 쓰지 않기)
ros2 launch stack_master base_system_launch.xml map_name:=berlin
# 2 · 장애물과 랩 기록
ros2 launch race_manager race_manager_launch.xml map_name:=berlin seed:=2026 num_obstacles:=5 plot:=true
# 3, 4 · pp
ros2 launch controller_cpp mppi_controller_launch.xml map_name:=berlin
cd ~/forza_ws/.lab/pp/mppi_planner && python3 ros_node.py --cpp-pp --race-stack ~/forza_ws/race_stack --samples 0
# 3, 4 · learned (pp 대신)
cd ~/forza_ws/.lab/learned/mppi_planner && python3 ros_node.py --cpp-pp --race-stack ~/forza_ws/race_stack \
  --checkpoint ../share_student/planner_t227.pt --config ../share_student/planner_config.yaml \
  --gap true --hold-bonus 200 --raceline-lat-w 6 --collision-w 20 --samples 0
cd ~/forza_ws/.lab/learned/mppi_planner && python3 student_node.py \
  --checkpoint ../share_student/student_pr11b_a18.pt --imu-mode vr --record ''
```

## 참고

- 랩 시간은 채점기가 **실제 시계**로 잽니다(`race_manager/scorer.py`). PC가 느려 시뮬레이터가 늦게 돌면 랩 시간이 길어집니다.
- 교수님 도커 이미지가 없으면, 이 환경이 갖춰진 컨테이너를 `docker commit` → `docker save | gzip`으로 옮겨
  `docker load` 후 실행합니다(`docker run -it --net host --ipc host -e DISPLAY=$DISPLAY -v /tmp/.X11-unix:/tmp/.X11-unix <이미지> bash`, 화면은 호스트에서 `xhost +local:`).
  이미지를 만들기 전에 `~/.git-credentials` 같은 인증 정보를 빼 두세요.

## 실습실 결과 (2026-12-07, 실습실 PC AIX411-37)

### #13 학습 컨트롤러 + GT 없는 측위, 105바퀴

`#13_learned_controller`(`02430d1`, `student_pr11b_a18.pt`, `planner_t227.pt`) + 측위(`#12_pf_scan_refine`,
`pose_source:=pf odom_source:=model`), Berlin, 장애물 5개, seed 2026(팀 README 예시 값, 평가 seed와 무관), 손으로 실행(3절, `plot:=true`).
채점기 원문: [results_1207/learned_pf_obs5_seed2026_105laps.txt](results_1207/learned_pf_obs5_seed2026_105laps.txt)
(실행을 끝낼 때 끊긴 미완료 바퀴는 집계에서 뺐습니다.)

| 항목 | 값 |
|---|---|
| 완주 바퀴 | **105** (약 16.5분) |
| 최고 랩 | **7.68초** (64바퀴째) |
| 정상 랩 101개 | 중앙값 **8.19초**, 평균 8.22초, 범위 7.68~8.92초, 8초 미만 27바퀴 |
| 평가 형식으로 본 처음 10바퀴 | 무충돌 10바퀴 연속, 최고 7.92초, 합계 82.8초 |
| 충돌 | **0회** (완주한 105바퀴 기준) |
| 느린 바퀴 | 41(9.91초), 67(40.46초), 69(14.93초): 장애물 앞에서 멈췄다가 다시 출발.<br>99(97.30초, `partial`): 멈춰서 손으로 옮긴 바퀴라 채점기가 무효 처리 |

- 멈춤은 모두 **S자 구간에 장애물 두 개가 연달아 놓인 배치**에서만 일어났습니다. 벽이나 장애물에 닿기 전에 플래너 경로 속도가 0이 되어 서는 것(hold)이라 충돌로 세지지 않습니다.
  평가 규칙상 충돌은 아니지만, 3분 안에 바퀴를 채우지 못하는 손해가 됩니다. 플래너 쪽 과제입니다.
- 주행 중 GT 토픽 구독은 채점기(`scorer`)뿐입니다.

### 토픽 주기와 지연 (#13 + 측위, 장애물 5개, 주행 중 `ros2 topic hz` / `ros2 topic delay`와 노드 로그)

| 토픽 / 단계 | 값 |
|---|---|
| `/scan` | 100 Hz (최대 간격 13 ms), 전달 지연 8 ms |
| `/car_state/pose` | 50 Hz (최대 31 ms) |
| `/local_waypoints` | 20 Hz (최대 66 ms) |
| `/drive` | 40 Hz (최대 27 ms) |
| 라이다 → 측위 결과 (`/pf/viz/inferred_pose` delay) | 17 ms (최대 36 ms), 측위 계산 약 9 ms |
| 플래너 계산 (`latency`) | 10 ms (`K_eval` 128 샘플 × 10점) |
| 학습 컨트롤러 계산 (`ms/tick`) | 1.1 ms |
| 라이다 → 최종 명령 | 명령의 라이다 데이터 나이 약 37 ms. 새 장애물 반응 평균 약 60 ms, 최악 약 110 ms (플래너 20 Hz 대기 포함, 8 m/s에서 약 0.5 m) |

모든 토픽이 설계 주기대로 밀림 없이 나왔고(최대 간격 ≤ 평균 주기의 1.3배), 계산 시간은 주기보다 훨씬 짧습니다.
지연의 대부분은 플래너 20 Hz 차례를 기다리는 시간입니다.

### GPU

플래너, 학습 컨트롤러, C++ MPPI 컨트롤러, 측위 모두 **CPU**로 돕니다. 컨테이너에 GPU가 연결돼 있지 않고(`DeviceRequests: null`),
PyTorch는 CPU 전용판(`2.14.1+cpu`)이며, 주행 코드에는 cuda 사용이 없습니다(학습 스크립트에만 있음).
계산이 주기보다 훨씬 짧아 GPU로 옮겨도 반응 속도 이득은 거의 없습니다.

### #11_pp + 측위 (같은 조건, 손으로 실행)

랩이 9초대로 #13보다 느리고 헤어핀 장애물 앞 정지가 더 잦았습니다. #11_pp README의 GT 결과
(장애물 5개 seed 40개: 중앙값 9.15초, 멈춤 16, 대부분 s≈24 m 헤어핀)와 같은 경향입니다. 판별 기록은 정리하지 않았습니다.
