"""Knob registry: maps a short knob name to the file/key it changes, and writes spec files.

knob prefixes
  sm.<key>     state_machine_params.yaml           (state_machine.ros__parameters.<key>)
  l1.<key>     config/NUC2/l1_params.yaml          (controller.ros__parameters.<key>)
  det.<key>    opponent_tracker_params_cpp.yaml    (detect.ros__parameters.<key>)
  pf.<key>     particle_filter localize.yaml       (particle_filter.ros__parameters.<key>)
  ekf.<key>    state_estimation ekf_sim.yaml       (ekf_filter_node.ros__parameters.<key>)
  speed        maps/hyhall12/speed_scaling.yaml    (speed_scaler.ros__parameters.global_limit)
  sp.<name>    spline_planner.py constants          (see SP)
  trk.<name>   tracking.py constants                (see TRK)
  tln.<name>   ofc inference_node.py constants      (see TLN)
"""

import json
import re
import os

SPECS = '/home/misys/forza_ws/tuning/specs/queue'

YAML = {
    'sm': ('stack_master:share/stack_master/config/state_machine_params.yaml', 'state_machine.ros__parameters'),
    'l1': ('stack_master:share/stack_master/config/NUC2/l1_params.yaml', 'controller.ros__parameters'),
    'det': ('stack_master:share/stack_master/config/opponent_tracker_params_cpp.yaml', 'detect.ros__parameters'),
    'pf': ('particle_filter:share/particle_filter/config/localize.yaml', 'particle_filter.ros__parameters'),
    'ekf': ('state_estimation:share/state_estimation/config/ekf_sim.yaml', 'ekf_filter_node.ros__parameters'),
}

SP_FILE = 'spline_planner:spline_planner/spline_planner.py'
NUM = r'-?[0-9][0-9.e-]*'
# a bare literal to the end of the line (comments allowed), so '-1 * param.value' is not hit
END = r'(?=\s*(?:#.*)?$)'
# name -> (regex with one group kept as prefix, format of the replacement)
SP = {
    # declared ROS params (initial values; pre_apex are stored negative)
    'pre_apex_0': (r'^(\s*self\.pre_apex_0 = )' + NUM, '{}'),
    'pre_apex_1': (r'^(\s*self\.pre_apex_1 = )' + NUM, '{}'),
    'pre_apex_2': (r'^(\s*self\.pre_apex_2 = )' + NUM, '{}'),
    'post_apex_0': (r'^(\s*self\.post_apex_0 = )' + NUM, '{}'),
    'post_apex_1': (r'^(\s*self\.post_apex_1 = )' + NUM, '{}'),
    'post_apex_2': (r'^(\s*self\.post_apex_2 = )' + NUM, '{}'),
    'evasion_dist': (r'^(\s*self\.evasion_dist = )' + NUM, '{}'),
    'obs_traj_tresh': (r'^(\s*self\.obs_traj_tresh = )' + NUM, '{}'),
    'spline_bound_mindist': (r'^(\s*self\.spline_bound_mindist = )' + NUM, '{}'),
    'fixed_pred_time': (r'^(\s*self\.fixed_pred_time = )' + NUM, '{}'),
    'kd_obs_pred': (r'^(\s*self\.kd_obs_pred = )' + NUM, '{}'),
    # hard-coded constants
    'lookahead': (r'^(\s*self\.lookahead = )' + NUM, '{}'),
    'outside_scale': (r'(si = s_apex \+ dst \* )1\.75', '{}'),
    'inside_speed': (r'(\.vx_mps \* )0\.9', '{}'),
    'side_switch_d': (r'(if abs\(self\.cur_d\) > )0\.5', '{}'),
    'vel_scale_max': (r'(np\.clip\(1\.0 \+ self\.cur_vs / self\.gb_vmax, 1, )1\.5', '{}'),
    'pred_window': (r'(% self\.gb_max_s < )10(:  # TODO make param)', '{}'),
}

TRK_FILE = 'perception:perception/tracking.py'
TRK = {
    'ttl_dynamic': (r'^(\s*Opponent_state\.ttl = )' + NUM, '{}'),
    'ratio_to_glob_path': (r'^(\s*Opponent_state\.ratio_to_glob_path = )' + NUM, '{}'),
    'ttl_static': (r'^(\s*ObstacleSD\.ttl = )' + NUM, '{}'),
    'min_nb_meas': (r'^(\s*ObstacleSD\.min_nb_meas = )' + NUM, '{}'),
    'min_std': (r'^(\s*ObstacleSD\.min_std = )' + NUM, '{}'),
    'max_std': (r'^(\s*ObstacleSD\.max_std = )' + NUM, '{}'),
    'dist_deletion': (r'^(\s*self\.dist_deletion = )' + NUM, '{}'),
    'dist_infront': (r'^(\s*self\.dist_infront = )' + NUM, '{}'),
    'vs_reset': (r'^(\s*self\.vs_reset = )' + NUM, '{}'),
    'max_dist': (r'(self\.declare_parameter\("max_dist", )' + NUM, '{}'),
    'var_pub': (r'(self\.declare_parameter\("var_pub", )' + NUM, '{}'),
}

TLN_FILE = 'ofc:ofc/inference_node.py'
TLN = {
    'ema_alpha': (r'^(EMA_ALPHA = )' + NUM, '{}'),
    'deadzone': (r'^(STEERING_DEADZONE_RAD = )' + NUM, '{}'),
    'curve_speed_weight': (r'^(CURVE_SPEED_WEIGHT = )' + NUM, '{}'),
    'v_min': (r'^(V_MIN = )' + NUM, '{}'),
    'v_max': (r'^(V_MAX = )' + NUM, '{}'),
    'steer_abs_max': (r'^(STEER_ABS_MAX = )' + NUM, '{}'),
    'clamp': (r"(\('clamp_range_max_m', )10\.0(\))", '{}'),
    'model': (r"(self\.declare_parameter\('model', ')TLN_aug\.keras(')", '{}'),
}

PY = {'sp': (SP_FILE, SP), 'trk': (TRK_FILE, TRK), 'tln': (TLN_FILE, TLN)}


def spec_from_knobs(exp_id, controller, knobs, note='', seed=None):
    spec = {'id': exp_id, 'controller': controller, 'knobs': knobs, 'note': note,
            'yaml': {}, 'maps_yaml': {}, 'py': {}}
    if seed is not None:
        spec['seed'] = seed
    for k, v in knobs.items():
        if k == 'trk.yaml_root_fix':
            # opponent_tracker_params.yaml is keyed 'perception:' but the node is named 'tracking'
            if v:
                spec.setdefault('text', {})['stack_master:share/stack_master/config/opponent_tracker_params.yaml'] = [
                    [r'^perception:\n  ros__parameters:\n(.*\n)*?    tracking:\n', 'tracking:\n  ros__parameters:\n']]
            continue
        if k == 'speed':
            spec['maps_yaml'].setdefault('speed_scaling.yaml', {})[
                'speed_scaler.ros__parameters.global_limit'] = v
            continue
        pre, name = k.split('.', 1)
        if pre in YAML:
            f, root = YAML[pre]
            spec['yaml'].setdefault(f, {})[f'{root}.{name}'] = v
        elif pre in PY:
            f, table = PY[pre]
            pat, fmt = table[name]
            if pat.startswith('^'):
                pat += END
            if name.startswith('pre_apex'):
                v = -abs(v)
            repl = r'\g<1>' + fmt.format(v) + (r'\g<2>' if re.compile(pat).groups == 2 else '')
            spec['py'].setdefault(f, []).append([pat, repl])
        else:
            raise KeyError(k)
    return spec


def write(exp_id, controller, knobs, note='', seed=None):
    spec = spec_from_knobs(exp_id, controller, knobs, note, seed)
    path = os.path.join(SPECS, f'{exp_id}.json')
    with open(path, 'w') as f:
        json.dump(spec, f, indent=1, ensure_ascii=False)
    return path
