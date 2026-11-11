#!/bin/bash
# wait until specs/done holds at least N files (or timeout seconds), then print queue log tail
N=$1; T=${2:-3600}; t0=$(date +%s)
while [ $(ls /home/misys/forza_ws/tuning/specs/done | wc -l) -lt $N ] && [ $(( $(date +%s) - t0 )) -lt $T ]; do sleep 15; done
ls /home/misys/forza_ws/tuning/specs/done | wc -l
