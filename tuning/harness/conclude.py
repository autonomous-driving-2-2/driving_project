#!/usr/bin/env python3
"""Builds shared_dir/.vscode/test_conclusion.json from the raw results plus the hand-written
analysis in tuning/analysis.json.

analysis.json:
{
  "protocol": {...}, "findings": [...], "best": {...},
  "rounds": [{"round": "...", "goal": "...", "ids": [...], "trend": "...", "cause": "..."}],
  "notes": {"<exp_id>": {"trend": "...", "cause": "..."}}
}
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from summarize import load  # noqa: E402
import aggregate  # noqa: E402

TUNING = '/home/misys/forza_ws/tuning'
OUT = '/home/misys/shared_dir/.vscode/test_conclusion.json'


def result_block(r):
    e = r['eval']
    return {
        'status': e.get('status'),
        'laps': e.get('laps_done'),
        'success_rate': e.get('success_rate'),
        'mean_clean_lap_s': e.get('mean_clean_lap'),
        'best_clean_lap_s': e.get('best_clean_lap'),
        'mean_lap_all_s': e.get('mean_lap_all'),
        'collisions_obstacle': e.get('n_obstacle'),
        'collisions_wall': e.get('n_wall'),
        'stuck': e.get('n_stuck'),
        'state_time_s': e.get('state_time_s'),
        'failure_points': sorted({f"{ev['kind']}@s={ev['s']:.1f}({ev['state']})"
                                  for lap in e.get('laps', []) for ev in lap['events']}),
        'pf_hz': e.get('rates_hz', {}).get('pf_pose'),
    }


def main():
    with open(os.path.join(TUNING, 'analysis.json')) as f:
        an = json.load(f)
    results = {r['id']: r for r in load([])}
    out = {k: an[k] for k in ('protocol', 'best', 'findings') if k in an}
    out['multi_seed'] = None
    out['aggregated_by_config'] = None
    rounds = []
    for rd in an.get('rounds', []):
        exps = []
        ids = list(rd.get('ids', []))
        for pre in rd.get('id_prefix', []):
            ids += sorted(i for i in results if i.startswith(pre) and i not in ids)
        for i in ids:
            r = results.get(i)
            if r is None:
                continue
            note = an.get('notes', {}).get(i, {})
            exps.append({
                'id': i,
                'controller': r['spec']['controller'],
                'seed': r.get('seed'),
                'params': r['spec'].get('knobs', {}),
                'intent': r['spec'].get('note', ''),
                'result': result_block(r),
                **({'trend': note['trend']} if 'trend' in note else {}),
                **({'cause': note['cause']} if 'cause' in note else {}),
            })
        rounds.append({k: v for k, v in rd.items() if k not in ('ids', 'id_prefix')} | {'experiments': exps})
    out['rounds'] = rounds
    # same config run several times -> mean; sorted by success then clean lap time
    agg = {}
    for ctrl in ('TLN', 'MAP', 'PP'):
        rows = [(json.loads(k[1]), aggregate.row(v, 2026)) for k, v in aggregate.groups(ctrl).items()]
        rows = [kr for kr in rows if kr[1]]
        for knobs, r in rows:
            lap = r['clean_lap_mean']
            r['time_per_success_s'] = round(lap / r['success_mean'], 2) if lap and r['success_mean'] else None
        rows.sort(key=lambda kr: (-kr[1]['success_mean'], kr[1]['clean_lap_mean'] or 99))
        agg[ctrl] = [{'params': k, **{x: r[x] for x in ('n', 'success_mean', 'success_runs', 'clean_lap_mean',
                                                        'clean_lap_best', 'time_per_success_s', 'lowpf_runs')}}
                     for k, r in rows[:15]]
    multi = {}
    for ctrl in ('TLN', 'MAP', 'PP'):
        rows = [(json.loads(k[1]), aggregate.row(v)) for k, v in aggregate.groups(ctrl).items()]
        rows = [kr for kr in rows if kr[1]['n_seeds'] >= 2]
        rows.sort(key=lambda kr: (-kr[1]['n_seeds'], -kr[1]['seed_avg_success'], kr[1]['clean_lap_mean'] or 99))
        multi[ctrl] = [{'params': k, **{x: r[x] for x in ('n_seeds', 'seed_avg_success', 'per_seed_success',
                                                          'clean_lap_mean', 'clean_lap_best', 'n')}}
                       for k, r in rows]
    out['multi_seed'] = {'note': 'seed 2026/7/42/1234 교차 검증. seed별 평균을 낸 뒤 seed 간 평균(seed_avg_success)', **multi}
    out['aggregated_by_config'] = {
        'note': 'seed 2026에서 같은 파라미터 조합의 반복 실행을 묶은 평균. time_per_success_s = 성공 랩 평균 / 성공률 (작을수록 성공률·랩타임 종합 우수)',
        **agg}
    tmp = OUT + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    os.replace(tmp, OUT)
    print(f'wrote {OUT}: {sum(len(r["experiments"]) for r in rounds)} experiments')


if __name__ == '__main__':
    main()
