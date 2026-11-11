#!/usr/bin/env python3
"""Prints a compact table of results. usage: summarize.py [id-prefix ...]"""

import glob
import json
import os
import sys

RESULTS = '/home/misys/forza_ws/tuning/results'


def load(prefixes):
    rows = []
    for p in sorted(glob.glob(os.path.join(RESULTS, '*.json'))):
        r = json.load(open(p))
        if 'eval' not in r:
            continue
        if prefixes and not any(r['id'].startswith(x) for x in prefixes):
            continue
        rows.append(r)
    return rows


def fmt(r):
    e = r['eval']
    st = e.get('state_time_s', {})
    hz = e.get('rates_hz', {})
    events = {}
    for lap in e.get('laps', []):
        for ev in lap['events']:
            key = f"{ev['kind'][0]}@{ev['s']:.0f}"
            events[key] = events.get(key, 0) + 1
    top = ' '.join(f'{k}x{v}' for k, v in sorted(events.items(), key=lambda kv: -kv[1])[:5])
    return (f"{r['id']:<28} {r['spec']['controller']:<4} {e.get('status', '?'):<13} "
            f"succ={e.get('success_rate')!s:<5} mean={e.get('mean_clean_lap')!s:<7} "
            f"best={e.get('best_clean_lap')!s:<7} all={e.get('mean_lap_all')!s:<7} "
            f"o/w/s={e.get('n_obstacle')}/{e.get('n_wall')}/{e.get('n_stuck')} "
            f"TR={st.get('TRAILING', 0):.0f} OT={st.get('OVERTAKE', 0):.0f} "
            f"pf={hz.get('pf_pose')} | {top}  {r['spec'].get('knobs', {})}")


if __name__ == '__main__':
    for r in load(sys.argv[1:]):
        print(fmt(r))
