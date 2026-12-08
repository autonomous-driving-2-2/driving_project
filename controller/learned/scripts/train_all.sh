# 처음부터 전체: DAgger → 48 시드 평가로 최선 student → PPO → 48 시드 평가 (pr11b_a18 을 만든 순서)
#   bash train_all.sh TAG
source "$(dirname "$0")/common.sh"
TAG=$1; S=scripts
echo "$(ts) DAgger dg$TAG"; TDEV=cuda bash $S/dagger.sh dg$TAG 6 > runs/dg$TAG.log 2>&1
bash $S/eval48.sh runs/e1_$TAG $(for c in s2 s3 s4 s5 s6; do echo runs/dg$TAG/$c.pt; done) > runs/e1_$TAG.txt
BEST=$(tail -n 1 runs/e1_$TAG.txt | awk '{print $2}')
echo "$(ts) best $BEST → PPO pr$TAG"; bash $S/ppo.sh pr$TAG runs/dg$TAG/${BEST#dg$TAG}.pt 36 > runs/pr$TAG.log 2>&1
bash $S/eval48.sh runs/e2_$TAG $(for c in a12 a18 a24 a30 a36; do echo runs/pr$TAG/$c.pt; done) > runs/e2_$TAG.txt
tail -n 8 runs/e2_$TAG.txt; echo "$(ts) END"
