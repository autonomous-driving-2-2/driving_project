# 학습 컨트롤러 스크립트 공통 설정 (source 해서 씀). 결과는 controller/learned/runs/<TAG>.
#   플래너 = mppi_base_planner/configs/drive.yaml + checkpoint.pt (기본값), ROS 타이밍 흉내 (경로 지연 15±5 ms).
#   student 입력 흉내: IMU = ROS 브리지식 (ax = d속력/dt, ay = 속력·r), 경로 11 점, 휠 속도 오차.
LEARNED=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$LEARNED"
export NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export STUDENT_IMU=ros STUDENT_NPATH=11 STUDENT_VX_NOISE=0.05,0.15
GPY=${GPY:-/home/misys/venvs/torch_gpu/gpy}              # GPU torch 파이썬 (student 학습, PPO, GPU teacher)
P=${P:-14}                                               # 병렬 작업 수
TEACHER="--teacher-opt threads=1 w_ds=50 w_prog=20 w_clr=1000 K=1024 over_scale=1.0 over_add=0.0"
B="--threads 1 --latency 15 5 --start-back 0.5"          # rollout.py 공통 인자
IMUS=("0.02,0.3,0.3" "0.05,0.7,0.7" "0.1,1.5,1.5")       # IMU 잡음 σ (yaw rate, ax, ay), 작업마다 돌려 씀
ADS=(0 10 20)                                            # 명령 적용 지연 [ms], 작업마다 돌려 씀
EVAL_IMU=0.05,0.7,0.7
EVAL_SEEDS="2026 7 11 13 21 33 41 57 63 77 89 97"
ts() { date '+%F %T'; }
run_jobs() { grep -v '^\s*$' | xargs -P "$P" -I{} bash -c "{}"; }   # 표준입력 한 줄 = 명령 하나
