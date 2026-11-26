# MPPI 예측 필터 + TinyLidarNet

양진우 / 예외상황 대응 파트

MPPI의 조향·속도 명령을 적용하기 전에 LiDAR와 차량 동역학으로 0.45초 뒤까지 충돌을 확인한다. MPPI 명령이 위험하면 교수님이 배포한 TLN 명령과 다른 조향·속도 후보를 비교한다. MPPI와 TLN 가중치는 수정하지 않았다.

## 구성

- `lidar_dynamic_guard.py`: 충돌 예측과 명령 선택
- `mppi_tln_bridge.py`: 상위 `mppi_planner/` 연결
- `mppi_tln_guard_ros.py`: ROS 입출력과 최종 `/drive` 발행
- `tln_policy.py`: 원본 TLN 추론과 출력 후처리
- `search_dynamic_racing.py`, `evaluate_frozen_racing_faults.py`: 정상 주행·고장 주입 평가
- `ablate_racing_supervisor.py`: 속도 상향·필터·TLN 기여 비교
- `config/selection.json`: 당시 선택한 설정
- `evaluation/`: 중간발표 때 사용한 평가 기록

## 실행

Ubuntu 22.04 / ROS 2 Humble / 수업 Docker 환경 기준이다. 루트 README대로 `race_stack`을 받아 빌드하고, 같은 Python 환경에 TensorFlow·PyTorch·Numba가 필요하다. 버전은 `requirements.txt`를 참고한다. 교수님 모델 `race_stack/install/ofc/share/ofc/models/TLN_aug.keras`도 있어야 한다.

```bash
cd /home/misys/forza_ws
source /opt/ros/humble/setup.bash
source race_stack/install/setup.bash

# 루트 README의 시뮬레이터와 race_manager를 먼저 실행한 뒤 사용
python3 tln_planner/mppi_tln_guard_ros.py
```

이 노드가 MPPI까지 불러오므로 `mppi_planner/ros_node.py` 및 다른 `/drive` 발행 제어기와 동시에 실행하지 않는다. 기본 입력은 `/scan`, `/car_state/pose_GT`, `/car_state/odom_GT`다. 필터 자체는 전역 위치를 받지 않지만 MPPI는 전역 위치를 사용한다.

다른 경로에 설치했다면 `RACE_STACK`, `MPPI_PLANNER_DIR`, `TLN_MODEL_PATH` 환경변수로 지정할 수 있다.

```bash
# GUI 없이 동일 설정을 평가한다. 새 기록은 runs/에 저장된다.
python3 tln_planner/search_dynamic_racing.py test
python3 tln_planner/evaluate_frozen_racing_faults.py
python3 tln_planner/ablate_racing_supervisor.py
```

`TLN_RESULTS_DIR`로 결과 폴더를 바꿀 수 있다. 같은 폴더의 기존 seed 결과는 재사용하므로 설정·모델을 바꿀 때는 새 폴더를 사용한다.

## 확인한 결과

HYHALL12, 정적 장애물, 1회 순방향 완주 실험이다. 첫 충돌 또는 25초에 종료하며 공식 ROS 3바퀴 점수와는 다르다. 고장 주입은 2~3초 구간의 계획 갱신 중단 또는 위치·방향 오차다. 두 고장 실험은 같은 8개 배치를 사용했다.

| 조건 | MPPI 완주 | 필터+TLN 완주 | 충돌 실험 수 |
| --- | --- | --- | --- |
| 정상 20개 | 20/20 | 20/20 | 0 → 0 |
| 계획 갱신 중단 8개 | 3/8 | 8/8 | 5 → 0 |
| 측위 오차 주입 8개 | 7/8 | 8/8 | 1 → 0 |

당시 설정에는 목표 속도 4% 상향이 포함되어 시간 단축을 TLN 성과로 단정할 수 없다. 정상 실험의 ‘충돌 감소+시간 개선’ 목표는 미달성(`final_test_result.json`의 `passed: false`)이다. 개발 실험에서는 TLN을 뺀 필터도 8/8 완주해 TLN만의 효과는 아직 확인하지 못했다.

현재는 주행 중 TLN을 계속 계산한다. 위험할 때만 추론하는 구조, 동일 속도 조건 비교, 예외상황 추가학습은 다음 작업이다. 모든 후보가 위험하면 선택된 명령의 안전을 보장하지 않는다.

공유하면서 개인 경로와 불필요한 학습 모델 의존성을 정리했다. 필터 계산은 원본 그대로이며, 과거 평가 파일의 코드 해시는 당시 원본 기준이다. 변경 내역과 모델 해시는 `evaluation/provenance.json`에 있다. 새 환경에서 전체 평가를 다시 완료한 결과는 아니다.

## 참고

- [Tearle 등, A predictive safety filter for learning-based racing control (2021)](https://arxiv.org/abs/2102.11907): 명령의 미래 위험을 검사하고 필요할 때 수정하는 구조를 참고했다. 논문의 최적화·종단 안전 집합을 그대로 구현한 것은 아니다.
- [TinyLidarNet (2024)](https://arxiv.org/abs/2410.07447), [공식 코드](https://github.com/CSL-KU/TinyLidarNet): LiDAR 기반 대안 명령에 사용했다. 실제 실행 모델은 교수님 배포본이다.
