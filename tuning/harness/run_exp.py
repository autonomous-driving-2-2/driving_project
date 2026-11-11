#!/usr/bin/env python3
"""Runs one experiment in one slot: overlay -> base_system -> race_manager -> controller
-> supervisor, then tears everything down and stores the merged result.

usage: run_exp.py <spec.json> <slot> [--seed N] [--obstacles N] [--laps N]
"""

import argparse
import glob
import json
import os
import signal
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
import overlay  # noqa: E402

TUNING = overlay.TUNING
WPNTS = '/home/misys/forza_ws/race_stack/stack_master/maps/hyhall12/global_waypoints.json'

CONTROLLER_CMD = {
    'PP': 'ros2 launch stack_master head_to_head_launch.xml ctrl_algo:=PP',
    'MAP': 'ros2 launch stack_master head_to_head_launch.xml ctrl_algo:=MAP',
    'TLN': 'ros2 launch stack_master tln_launch.xml',
}


def launch(env_sh, cmd, log, cwd):
    f = open(log, 'w')
    return subprocess.Popen(['bash', '-c', f'source {env_sh} && exec {cmd}'],
                            stdout=f, stderr=subprocess.STDOUT, cwd=cwd,
                            start_new_session=True)


def stop(procs):
    for p in procs:
        if p.poll() is None:
            try:
                os.killpg(p.pid, signal.SIGINT)
            except ProcessLookupError:
                pass
    t0 = time.time()
    while time.time() - t0 < 15 and any(p.poll() is None for p in procs):
        time.sleep(0.3)
    for p in procs:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('spec')
    ap.add_argument('slot', type=int)
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--obstacles', type=int, default=9)
    ap.add_argument('--laps', type=int, default=10)
    a = ap.parse_args()

    with open(a.spec) as f:
        spec = json.load(f)
    exp_id = spec['id']
    seed = spec.get('seed', a.seed)
    inst = os.path.join(TUNING, 'instances', f'slot{a.slot}')
    domain = 20 + a.slot
    env_sh = overlay.build(inst, spec, domain)
    logs = os.path.join(inst, 'logs')
    os.makedirs(logs)
    rr = os.path.join(inst, 'race_result')
    os.makedirs(rr)

    procs = []
    t_begin = time.time()
    try:
        procs.append(launch(env_sh, 'ros2 launch stack_master base_system_launch.xml '
                            'map_name:=hyhall12 pose_source:=pf', f'{logs}/base.log', inst))
        time.sleep(10)
        procs.append(launch(env_sh, f'ros2 launch {TUNING}/launch/race_manager_tuning.xml '
                            f'map_name:=hyhall12 seed:={seed} num_obstacles:={a.obstacles} '
                            f'log_dir:={rr}', f'{logs}/race_manager.log', inst))
        time.sleep(3)
        procs.append(launch(env_sh, CONTROLLER_CMD[spec['controller']], f'{logs}/controller.log', inst))
        sup_out = os.path.join(inst, 'supervisor.json')
        sup = launch(env_sh, f'python3 {TUNING}/harness/supervisor.py --out {sup_out} '
                     f'--wpnts {WPNTS} --controller {spec["controller"]} --laps {a.laps}',
                     f'{logs}/supervisor.log', inst)
        sup.wait()
    finally:
        stop(procs + [sup] if 'sup' in dir() else procs)

    result = {'id': exp_id, 'harness': 'v2-lapsync', 'spec': spec, 'seed': seed, 'slot': a.slot,
              'obstacles': a.obstacles, 'started': time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(t_begin))}
    try:
        with open(sup_out) as f:
            result['eval'] = json.load(f)
    except Exception as e:  # noqa: BLE001
        result['eval'] = {'status': f'no_supervisor_output: {e}'}
    scorer = sorted(glob.glob(os.path.join(rr, 'race_result_*.json')))
    if scorer:
        with open(scorer[-1]) as f:
            sc = json.load(f)
        result['scorer'] = {k: sc.get(k) for k in ('laps_completed', 'best_lap', 'collisions', 'total_time')}
    out_dir = os.path.join(TUNING, 'results')
    with open(os.path.join(out_dir, f'{exp_id}.json'), 'w') as f:
        json.dump(result, f, indent=1, ensure_ascii=False)
    # keep logs for diagnosis
    keep = os.path.join(out_dir, 'logs', exp_id)
    os.makedirs(keep, exist_ok=True)
    for lg in glob.glob(f'{logs}/*.log'):
        subprocess.run(['bash', '-c', f'gzip -c {lg} > {keep}/{os.path.basename(lg)}.gz'])
    ev = result['eval']
    print(f"[{exp_id}] status={ev.get('status')} success={ev.get('success_rate')} "
          f"mean={ev.get('mean_clean_lap')} best={ev.get('best_clean_lap')} "
          f"obs={ev.get('n_obstacle')} wall={ev.get('n_wall')} stuck={ev.get('n_stuck')} "
          f"rates={ev.get('rates_hz')}", flush=True)


if __name__ == '__main__':
    main()
