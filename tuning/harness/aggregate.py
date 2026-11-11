#!/usr/bin/env python3
"""Groups finished runs by (controller, knobs) and prints mean success / clean lap time.

usage: aggregate.py [CONTROLLER] [--min-n N]
A run whose PF ran below 45 Hz (CPU contention) is counted separately as 'lowpf'.
"""

import json
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, '/home/misys/forza_ws/tuning/harness')
from summarize import load  # noqa: E402


def groups(controller=None):
    g = defaultdict(list)
    for r in load([]):
        e = r['eval']
        if e.get('laps_done', 0) < 10 or e.get('status') not in ('finished',):
            continue
        c = r['spec']['controller']
        if controller and c != controller:
            continue
        key = (c, json.dumps(r['spec'].get('knobs', {}), sort_keys=True))
        g[key].append(r)
    return g


def row(runs, seed=None):
    if seed is not None:
        runs = [r for r in runs if r.get('seed') == seed]
    if not runs:
        return None
    succ = [r['eval']['success_rate'] for r in runs]
    laps = [l['time'] for r in runs for l in r['eval']['laps'][:10] if l['clean']]
    lowpf = sum(1 for r in runs if (r['eval'].get('rates_hz', {}).get('pf_pose') or 99) < 45)
    by_seed = defaultdict(list)
    for r in runs:
        by_seed[r.get('seed')].append(r['eval']['success_rate'])
    seed_means = {s: round(float(np.mean(v)), 3) for s, v in sorted(by_seed.items())}
    return {
        'n': len(runs), 'success_mean': round(float(np.mean(succ)), 3),
        'success_runs': succ,
        'per_seed_success': seed_means,
        'seed_avg_success': round(float(np.mean(list(seed_means.values()))), 3),
        'n_seeds': len(seed_means),
        'clean_lap_mean': round(float(np.mean(laps)), 3) if laps else None,
        'clean_lap_best': round(min(laps), 3) if laps else None,
        'lowpf_runs': lowpf, 'ids': [r['id'] for r in runs],
    }


if __name__ == '__main__':
    ctrl = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith('--') else None
    min_n = int(sys.argv[sys.argv.index('--min-n') + 1]) if '--min-n' in sys.argv else 1
    multi = '--seeds' in sys.argv
    if multi:
        rows = [(k, row(v)) for k, v in groups(ctrl).items()]
        rows = [kv for kv in rows if kv[1]['n_seeds'] >= 2]
        rows.sort(key=lambda kv: (-kv[1]['n_seeds'], -kv[1]['seed_avg_success'], kv[1]['clean_lap_mean'] or 99))
        for (c, knobs), r in rows:
            print(f"{c:<4} seeds={r['n_seeds']} avg={r['seed_avg_success']:.2f} {r['per_seed_success']} "
                  f"lap={r['clean_lap_mean']}  {knobs}")
    else:
        rows = [(k, row(v, 2026)) for k, v in groups(ctrl).items()]
        rows = [kv for kv in rows if kv[1] and kv[1]['n'] >= min_n]
        rows.sort(key=lambda kv: (-kv[1]['success_mean'], kv[1]['clean_lap_mean'] or 99))
        for (c, knobs), r in rows:
            print(f"{c:<4} n={r['n']} succ={r['success_mean']:.2f} {r['success_runs']} "
                  f"lap={r['clean_lap_mean']} best={r['clean_lap_best']} lowpf={r['lowpf_runs']}  {knobs}")
