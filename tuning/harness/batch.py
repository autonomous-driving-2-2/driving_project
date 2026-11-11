#!/usr/bin/env python3
"""Runs many spec files over N parallel slots.

usage: batch.py --slots N [--laps 10] [--obstacles 9] [--skip-done] spec1.json spec2.json ...
"""

import argparse
import os
import queue
import subprocess
import sys
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(os.path.dirname(HERE), 'results')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--slots', type=int, required=True)
    ap.add_argument('--slot-offset', type=int, default=0)
    ap.add_argument('--laps', type=int, default=10)
    ap.add_argument('--obstacles', type=int, default=9)
    ap.add_argument('--skip-done', action='store_true')
    ap.add_argument('specs', nargs='+')
    a = ap.parse_args()

    q = queue.Queue()
    for s in a.specs:
        exp_id = os.path.splitext(os.path.basename(s))[0]
        if a.skip_done and os.path.exists(os.path.join(RESULTS, f'{exp_id}.json')):
            continue
        q.put(s)

    def worker(slot):
        while True:
            try:
                s = q.get_nowait()
            except queue.Empty:
                return
            subprocess.run([sys.executable, os.path.join(HERE, 'run_exp.py'), s, str(slot),
                            '--laps', str(a.laps), '--obstacles', str(a.obstacles)])

    threads = []
    for i in range(a.slots):
        t = threading.Thread(target=worker, args=(a.slot_offset + i,))
        t.start()
        threads.append(t)
        # stagger startups so launches don't all hit the CPU at once
        threading.Event().wait(4)
    for t in threads:
        t.join()


if __name__ == '__main__':
    main()
