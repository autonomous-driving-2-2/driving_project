# DAgger (2 단계): d0 = teacher 주행 기록 → student 학습 → i 번째: β = 0.5^i 확률로 teacher, 아니면 student 가 몰며 teacher 라벨 기록
#   bash dagger.sh TAG [ITERS=6]        (env TDEV=cuda: teacher 롤아웃 GPU)
source "$(dirname "$0")/common.sh"
TAG=$1; IT=${2:-6}; R=runs/$TAG; mkdir -p $R/eval
# TDEV=cuda: teacher 롤아웃 GPU 커널 (gpu_* 는 teacher 옵션 목록 뒤에 이어 붙음)
if [ "${TDEV:-cpu}" = cuda ]; then PYC=$GPY; TD="gpu_lanes=8 gpu_precision=fp32 --teacher-device cuda"; else PYC=python3; TD=""; fi
collect() {   # $1 반복, $2 student (none = teacher 만), $3 β — 맵 2 × 장애물 5 × 6 작업, IMU 잡음·지연·마찰 무작위
  mkdir -p $R/d$1
  for mp in hyhall12 berlin; do for ob in 0 3 5 7 9; do for k in 0 1 2 3 4 5; do
    sd=$((120000 + 1000 * $1 + 100 * ob + 10 * k + 1)); [ $mp = berlin ] && sd=$((sd + 5))
    f=$R/d$1/${mp}_o${ob}_$k.npz
    [ -f $f ] || echo "STUDENT_IMU_STD=${IMUS[$((k % 3))]} nice -n 5 $PYC -W ignore rollout.py $B $TEACHER $TD --pp-jitter 0.45 --act-delay ${ADS[$(((ob / 2 + k) % 3))]} --mu-rand 0.85 1.05 --student $2 --student-beta $3 --record $f --map $mp --obstacles $ob --seeds $sd $((sd + 2)) --laps 3 --out ${f%.npz}.json > /dev/null 2>&1"
  done; done; done | run_jobs
}
fit() {       # $1 출력 체크포인트 — 지금까지 모은 데이터 전부로
  $GPY train_student.py --data "$R/d*/*.npz" --out $1 --epochs 60 --hid 256 --aug 1 --wd 1e-3 2>&1 | tail -2
}
evals() {     # $1 체크포인트 이름 (student 단독, 장애물 0/5)
  for mp in hyhall12 berlin; do for ob in 0 5; do
    f=$R/eval/$1_o${ob}_$mp.json
    [ -f $f ] || echo "STUDENT_IMU_STD=$EVAL_IMU nice -n 5 python3 -W ignore rollout.py $B --teacher-opt threads=1 --pp-jitter 0.45 --act-delay 15 --student $R/$1.pt --map $mp --obstacles $ob --seeds $EVAL_SEEDS --laps 3 --out $f > /dev/null 2>&1"
  done; done | run_jobs
  python3 scripts/summary.py $R/eval | grep "^$1_"
}
echo "$(ts) d0 (teacher)"; collect 0 none 1.0; fit $R/s0.pt; evals s0
for i in $(seq 1 $IT); do
  beta=$(python3 -c "print(round(0.5 ** $i, 3))")
  echo "$(ts) d$i (student s$((i - 1)), β $beta)"; collect $i $R/s$((i - 1)).pt $beta; fit $R/s$i.pt; evals s$i
done
echo "$(ts) done"
