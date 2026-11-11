"""Builds a per-instance ament overlay so one experiment can change config files and
code constants without touching race_stack.

Layout of an instance directory:
    <inst>/install/<pkg>/...        copies of the packages we may modify
    <inst>/stack_master/maps/<map>  copy of the map folder (speed_scaling.yaml lives here)
    <inst>/env.sh                   environment for every process of this instance

The base_system launch resolves maps via $(find-pkg-prefix stack_master)/../../stack_master/maps,
which with the overlay prefix lands on <inst>/stack_master/maps.
"""

import json
import os
import re
import shutil

import yaml

RACE_STACK = '/home/misys/forza_ws/race_stack'
TUNING = '/home/misys/forza_ws/tuning'
FAKE_RVIZ = os.path.join(TUNING, 'fake_rviz')
PY_SITE = 'lib/python3.10/site-packages'

# packages copied into every instance (all small, ofc models are symlinked)
OVERLAY_PKGS = ['stack_master', 'state_estimation', 'particle_filter',
                'spline_planner', 'perception', 'ofc', 'state_machine']
PY_PKGS = ['spline_planner', 'perception', 'ofc', 'state_machine']


def _copy_pkg(pkg, dst_install):
    src = os.path.join(RACE_STACK, 'install', pkg)
    dst = os.path.join(dst_install, pkg)
    if pkg == 'ofc':
        # models are large and read-only: symlink them
        def ignore(d, names):
            return ['models'] if d.endswith('share/ofc') else []
        shutil.copytree(src, dst, symlinks=True, ignore=ignore)
        os.symlink(os.path.join(src, 'share/ofc/models'), os.path.join(dst, 'share/ofc/models'))
    else:
        shutil.copytree(src, dst, symlinks=True)


def _set_dotted(d, dotted, value):
    keys = dotted.split('.')
    cur = d
    for k in keys[:-1]:
        if k not in cur:
            raise KeyError(f'{dotted}: missing key {k}')
        cur = cur[k]
    if keys[-1] not in cur:
        raise KeyError(f'{dotted}: missing leaf {keys[-1]}')
    cur[keys[-1]] = value


def _edit_yaml(path, edits):
    with open(path) as f:
        data = yaml.safe_load(f)
    for dotted, value in edits.items():
        _set_dotted(data, dotted, value)
    with open(path, 'w') as f:
        yaml.safe_dump(data, f, sort_keys=False)


def _edit_py(path, subs):
    with open(path) as f:
        text = f.read()
    for pattern, repl in subs:
        new, n = re.subn(pattern, repl, text, flags=re.M)
        if n != 1:
            raise ValueError(f'{os.path.basename(path)}: pattern {pattern!r} matched {n} times')
        text = new
    with open(path, 'w') as f:
        f.write(text)


def build(inst_dir, spec, domain_id, map_name='hyhall12', headless=True):
    """spec keys (all optional):
        yaml: {"<pkg>:<path under install/<pkg>>": {"a.b.c": value}}
        maps_yaml: {"<file in map folder>": {"a.b": value}}
        py: {"<pkg>:<module file under site-packages>": [[regex, replacement], ...]}
    """
    if os.path.exists(inst_dir):
        shutil.rmtree(inst_dir)
    install = os.path.join(inst_dir, 'install')
    os.makedirs(install)
    for pkg in OVERLAY_PKGS:
        _copy_pkg(pkg, install)

    maps_dst = os.path.join(inst_dir, 'stack_master', 'maps', map_name)
    shutil.copytree(os.path.join(RACE_STACK, 'stack_master', 'maps', map_name), maps_dst)

    for key, edits in spec.get('yaml', {}).items():
        pkg, rel = key.split(':', 1)
        _edit_yaml(os.path.join(install, pkg, rel), edits)
    for fname, edits in spec.get('maps_yaml', {}).items():
        _edit_yaml(os.path.join(maps_dst, fname), edits)
    for key, subs in spec.get('py', {}).items():
        pkg, rel = key.split(':', 1)
        path = os.path.join(install, pkg, PY_SITE, rel)
        _edit_py(path, subs)
        cache = os.path.join(os.path.dirname(path), '__pycache__')
        shutil.rmtree(cache, ignore_errors=True)

    for key, subs in spec.get('text', {}).items():
        pkg, rel = key.split(':', 1)
        _edit_py(os.path.join(install, pkg, rel), subs)

    prefixes = ':'.join(os.path.join(install, p) for p in OVERLAY_PKGS)
    pypaths = ':'.join(os.path.join(install, p, PY_SITE) for p in PY_PKGS)
    # headless runs swap rviz2 for a stub and isolate the DDS domain; a "view" overlay keeps
    # RViz and the user's default domain so it behaves like the normal terminals
    rviz = f"{FAKE_RVIZ}:" if headless else ""
    dds = f"export ROS_DOMAIN_ID={domain_id}\nexport ROS_LOCALHOST_ONLY=1\n" if headless else ""
    env = f"""source /opt/ros/humble/setup.bash
source {RACE_STACK}/install/setup.bash
export AMENT_PREFIX_PATH={prefixes}:{rviz}$AMENT_PREFIX_PATH
export PYTHONPATH={pypaths}:$PYTHONPATH
{dds}export ROS_LOG_DIR={inst_dir}/roslog
export TF_FORCE_GPU_ALLOW_GROWTH=true
export TF_CPP_MIN_LOG_LEVEL=2
export TF_NUM_INTRAOP_THREADS=1
export TF_NUM_INTEROP_THREADS=1
export PYTHONUNBUFFERED=1
"""
    with open(os.path.join(inst_dir, 'env.sh'), 'w') as f:
        f.write(env)
    with open(os.path.join(inst_dir, 'spec.json'), 'w') as f:
        json.dump(spec, f, indent=2, ensure_ascii=False)
    return os.path.join(inst_dir, 'env.sh')
