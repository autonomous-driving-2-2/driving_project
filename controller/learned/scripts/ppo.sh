# PPO (3 단계, CleanRL 식): student 가 가우시안 탐색으로 몰며 전이 기록 → ppo_cleanrl.py 업데이트, 반복
#   bash ppo.sh TAG INIT_ACTOR [ITERS=36]   (보상 = 플래너 경로 진행 − 20·횡오차² − 0.2·[v<1.5] − 50·충돌, BC 정규화)
source "$(dirname "$0")/common.sh"
TAG=$1; A0=$2; IT=${3:-36}; R=runs/$TAG; mkdir -p $R/eval
PPO="--crash 50 --bc-coef 1 --reward path --w-lat 20 --v-slow 1.5 --w-slow 0.2 ${PPO_EXTRA:-}"
[ -f $R/a0.pt ] || $GPY -c "import torch, numpy as np; ck = torch.load('$A0', weights_only=False); ck.setdefault('logstd', np.log(np.array([0.05, 0.03], np.float32))); torch.save(ck, '$R/a0.pt')"
collect() {   # $1 반복
  mkdir -p $R/it$1
  for mp in hyhall12 berlin; do for ob in 0 3 5 7 9; do for k in 0 1 2 3 4 5; do
    sd=$((30000 + 1000 * $1 + 100 * ob + 10 * k + 1)); [ $mp = berlin ] && sd=$((sd + 5))
    f=$R/it$1/${mp}_o${ob}_$k.npz
    [ -f $f ] || echo "STUDENT_IMU_STD=${IMUS[$((k % 3))]} nice -n 5 python3 -W ignore rollout.py $B --teacher-opt threads=1 --pp-jitter 0.45 --act-delay ${ADS[$(((ob / 2 + k) % 3))]} --mu-rand 0.85 1.05 --student $R/a$1.pt --ppo-sigma ckpt --ppo-record $f --map $mp --obstacles $ob --seeds $sd --laps 2 --out ${f%.npz}.json > /dev/null 2>&1"
  done; done; done | run_jobs
}
evals() {     # $1 반복 (마찰 1.0 / 0.9)
  for mp in hyhall12 berlin; do for mu in 1.0 0.9; do
    f=$R/eval/a$1_mu${mu}_$mp.json
    [ -f $f ] || echo "STUDENT_IMU_STD=$EVAL_IMU nice -n 5 python3 -W ignore rollout.py $B --teacher-opt threads=1 --pp-jitter 0.45 --act-delay 15 --student $R/a$1.pt --mu-scale $mu --map $mp --obstacles 5 --seeds $EVAL_SEEDS --laps 3 --out $f > /dev/null 2>&1"
  done; done | run_jobs
  python3 scripts/summary.py $R/eval | grep "^a$1_"
}
echo "$(ts) eval a0"; evals 0
for i in $(seq 0 $((IT - 1))); do
  [ -f $R/a$((i + 1)).pt ] && continue
  echo "$(ts) iter $i"; collect $i
  [ -f $R/critic.pt ] || $GPY ppo_cleanrl.py --data "$R/it$i/*.npz" --actor $R/a$i.pt --ref $R/a0.pt --critic $R/critic.pt --out $R/tmp.pt --critic-only true $PPO 2>&1 | grep -E "explained|Error"
  $GPY ppo_cleanrl.py --data "$R/it$i/*.npz" --actor $R/a$i.pt --ref $R/a0.pt --critic $R/critic.pt --out $R/a$((i + 1)).pt $PPO 2>&1 | grep -E "early|explained|Error"
  [ $(((i + 1) % ${EV:-6})) -eq 0 ] && { echo "$(ts) eval a$((i + 1))"; evals $((i + 1)); }
done
echo "$(ts) done"
