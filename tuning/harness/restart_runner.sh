#!/bin/bash
# drain the running runner (STOP already touched), then start a fresh one with N slots
N=${1:-5}
while pgrep -f "harness/queue_runner.py" >/dev/null; do sleep 10; done
rm -f /home/misys/forza_ws/tuning/STOP
cd /home/misys/forza_ws/tuning && nohup python3 harness/queue_runner.py --slots $N >> results/queue.log 2>&1 &
echo "restarted with $N slots at $(date +%T)"
