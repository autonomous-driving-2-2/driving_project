#!/usr/bin/env python3
"""Persistent runner: N slots keep pulling specs from specs/queue (sorted by name) until
the file tuning/STOP exists. A spec moves queue -> running -> done.

usage: nohup queue_runner.py --slots 6 &
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
TUNING = os.path.dirname(HERE)
Q = os.path.join(TUNING, 'specs', 'queue')
RUN = os.path.join(TUNING, 'specs', 'running')
DONE = os.path.join(TUNING, 'specs', 'done')
STOP = os.path.join(TUNING, 'STOP')
lock = threading.Lock()


def take():
    with lock:
        names = sorted(n for n in os.listdir(Q) if n.endswith('.json'))
        if not names:
            return None
        src = os.path.join(Q, names[0])
        dst = os.path.join(RUN, names[0])
        shutil.move(src, dst)
        return dst


def worker(slot, laps, obstacles):
    while not os.path.exists(STOP):
        spec = take()
        if spec is None:
            time.sleep(5)
            continue
        print(f'{time.strftime("%H:%M:%S")} slot{slot} start {os.path.basename(spec)}', flush=True)
        for attempt in range(2):
            subprocess.run([sys.executable, os.path.join(HERE, 'run_exp.py'), spec, str(slot),
                            '--laps', str(laps), '--obstacles', str(obstacles)])
            # a stack that never got going (startup race) is retried once, not scored
            try:
                with open(spec) as f:
                    exp_id = json.load(f)['id']
                with open(os.path.join(TUNING, 'results', f'{exp_id}.json')) as f:
                    status = json.load(f)['eval'].get('status', '')
            except Exception:  # noqa: BLE001
                status = 'missing'
            if status not in ('start_timeout', 'no_odom', 'missing'):
                break
            print(f'{time.strftime("%H:%M:%S")} slot{slot} retry {os.path.basename(spec)} ({status})', flush=True)
        shutil.move(spec, os.path.join(DONE, os.path.basename(spec)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--slots', type=int, default=6)
    ap.add_argument('--laps', type=int, default=10)
    ap.add_argument('--obstacles', type=int, default=9)
    a = ap.parse_args()
    for d in (Q, RUN, DONE):
        os.makedirs(d, exist_ok=True)
    # anything left in running from a crash goes back to the queue
    for n in os.listdir(RUN):
        shutil.move(os.path.join(RUN, n), os.path.join(Q, n))
    threads = []
    for i in range(a.slots):
        t = threading.Thread(target=worker, args=(i, a.laps, a.obstacles))
        t.start()
        threads.append(t)
        time.sleep(4)
    for t in threads:
        t.join()


if __name__ == '__main__':
    main()
