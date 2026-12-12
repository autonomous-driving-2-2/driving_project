# 후보 비교 평가: 장애물 5, 시드 48 개 × 맵 2 × 마찰 1.0 / 0.9, student 단독
#   bash eval48.sh OUTDIR CKPT...      → OUTDIR/<체크포인트 이름>_mu<μ>[b]_<맵>.json, 마지막에 요약
source "$(dirname "$0")/common.sh"
O=$1; shift; mkdir -p $O
SA=$(seq 301 7 462 | tr '\n' ' '); SB=$(seq 503 11 756 | tr '\n' ' ')
for ck in "$@"; do n=$(basename $(dirname $ck))$(basename $ck .pt)
  for mu in 1.0 0.9; do for mp in hyhall12 berlin; do for part in a b; do
    [ $part = a ] && { sd=$SA; sfx=""; } || { sd=$SB; sfx=b; }
    f=$O/${n}_mu${mu}${sfx}_$mp.json
    [ -f $f ] || echo "STUDENT_IMU_STD=$EVAL_IMU nice -n 10 python3 -W ignore rollout.py $B --teacher-opt threads=1 --pp-jitter 0.45 --act-delay 15 --student $ck --mu-scale $mu --map $mp --obstacles 5 --seeds $sd --laps 3 --out $f > /dev/null 2>&1"
  done; done; done
done | run_jobs
python3 scripts/summary.py $O
