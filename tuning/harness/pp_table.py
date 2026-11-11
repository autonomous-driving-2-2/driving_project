#!/usr/bin/env python3
"""PP configs relative to the PP base, multi-seed: seed-average success, clean lap, counts.

usage: pp_table.py   (prints configs measured on >= 2 seeds, best first)
"""

import json
import sys

import numpy as np

sys.path.insert(0, '/home/misys/forza_ws/tuning/harness')
import aggregate  # noqa: E402

# PP base of round P8 (later bases show up as diffs, e.g. l1.m_l1=0.4)
BASE = {'sp.obs_traj_tresh': 0.8, 'sp.evasion_dist': 0.5, 'sp.spline_bound_mindist': 0.2, 'speed': 0.55,
        'sm.lateral_width_gb_m': 0.4, 'det.boundaries_inflation': 0.1}


def label(knobs):
    if not knobs:
        return 'ORIGINAL (no changes)'
    diff = {k: v for k, v in knobs.items() if BASE.get(k) != v}
    missing = [k for k in BASE if k not in knobs]
    s = ', '.join(f'{k}={v}' for k, v in diff.items()) or 'BASE'
    if missing:
        s += '  [without ' + ', '.join(missing) + ']'
    return s


def rows():
    out = []
    for (c, kj), runs in aggregate.groups('PP').items():
        r = aggregate.row(runs)
        if r['n_seeds'] < 2:
            continue
        ev = [e for x in runs for l in x['eval']['laps'][:10] for e in l['events']]
        per_run = len(runs)
        out.append({
            'config': label(json.loads(kj)), 'n': r['n'], 'seeds': r['n_seeds'],
            'avg': r['seed_avg_success'], 'per_seed': r['per_seed_success'], 'lap': r['clean_lap_mean'],
            'obs': round(sum(e['kind'] == 'obstacle' for e in ev) / per_run, 1),
            'wall': round(sum(e['kind'] == 'wall' for e in ev) / per_run, 1),
            'stuck': round(sum(e['kind'] in ('stuck', 'no_progress') for e in ev) / per_run, 1),
        })
    out.sort(key=lambda d: (-d['seeds'], -d['avg'], d['lap'] or 99))
    return out


if __name__ == '__main__':
    for d in rows():
        print(f"{d['avg']:.2f}  n={d['n']:<2} seeds={d['seeds']} lap={d['lap']}  "
              f"per10laps obs/wall/stuck={d['obs']}/{d['wall']}/{d['stuck']}  {d['per_seed']}  {d['config']}")
