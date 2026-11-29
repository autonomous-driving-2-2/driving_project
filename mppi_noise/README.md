# MPPI 샘플링 개선 실험 — 양진우

기존 NN을 다시 학습하지 않고 노이즈 생성과 경로 유지 방식을 비교한다. 기존 체크포인트와 기본 실행 설정은 유지했다. 아직 최종 주행에 채택한 버전은 아니다.

- `sampling.py`: 실제 링 간 거리로 계산한 공간 LP / Laguerre-inspired 노이즈. 기존 링별 분산을 맞춘다.
- `quasi.py`: Sobol / Halton 샘플링. `proximal.py`: 이전 경로를 현재 차량 좌표로 재투영하고 NN을 비용 항으로 참고한다.
- `controller_cost.py`: C++ PP에 전달되는 웨이포인트 곡률을 경로 평가에도 사용한다.
- `experiments/`: 실제 C++ PP 클래스를 컴파일하는 진단 도구. 시뮬레이터와 race manager 원본은 수정하지 않는다.

현재 main에 있는 모델은 `p60`이고 README의 `t148` 모델은 저장소에 없다. 따라서 아래 실험을 팀의 13초 기록에 대한 개선 검증으로 해석하면 안 된다. 정확한 실험 조건과 한계는 [분석 기록](analysis_2026-11-29.txt), 수치는 `evidence/`에 정리한다.

## ROS 실행 설정

기존 C++ PP 실행 절차에서 MPPI 명령에 아래 옵션을 추가한다. 생략하면 기존 방식으로 실행한다. `base`는 사용 중인 모델 설정의 `smooth` / `smooth_vshift`와 맞춰야 한다.

```bash
cd ~/forza_ws/mppi_planner
python3 ros_node.py --cpp-pp --gap true --hold-bonus 200 --samples 0 \
  --sampling-config ../mppi_noise/configs/spatial_lp.yaml
# Laguerre 단독: spatial_laguerre.yaml
# 경로 유지 + PP 곡률 + Laguerre: controller_proximal_laguerre.yaml
```

## 진단 실험

ROS와 수업 스택 환경을 불러온 뒤 저장소 루트에서 실행한다. `--map-dir`에는 변경하지 않은 Berlin 리소스가 필요하다. `readme`는 PP 숫자만 재현한 별도 조건이며 누락된 t148 모델을 재현하지 않는다.

```bash
python3 mppi_noise/experiments/build_native.py --race-stack /home/misys/forza_ws/race_stack
python3 mppi_noise/experiments/verify_ros_geometry.py
python3 mppi_noise/experiments/screen_cpp.py \
  --race-stack /home/misys/forza_ws/race_stack --map-dir /path/to/berlin \
  --methods baseline lp laguerre controller_prox_laguerre --K 256 \
  --seeds 30103 30104 30105 --obstacles 9 --laps 20 --max-sim 600 --gap
python3 -m unittest discover -s mppi_noise/tests -v
```

이 도구는 GT 입력과 동기식 물리 시뮬레이션을 사용하고 첫 접촉에서 종료한다. ROS 전체 주행이나 공식 점수와 다르다. 장애물은 9개를 요청해도 배치 제약으로 적게 놓일 수 있어 실제 개수를 함께 저장한다. 충돌한 실행도 결과에 포함한다.

참고: [LP-MPPI](https://arxiv.org/abs/2503.11717), [Laguerre-MPPI](https://arxiv.org/abs/2611.24106), [ProxPI](https://arxiv.org/abs/2609.00941), [Halton-MPPI](https://doi.org/10.3390/drones10020096). 시간 기반 원 논문과 여기의 공간 기반 변형은 구분한다.
