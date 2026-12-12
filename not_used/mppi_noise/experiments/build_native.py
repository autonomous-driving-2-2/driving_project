"""Build the team's C++ PP in a private directory, without editing race_stack.

양진우. Requires g++, Git and PyYAML in the course Linux environment.
The optional readme profile changes only copied PP scalars, not the checkpoint.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
FILES = ('controller_cpp/include/pp.hpp', 'controller_cpp/src/pp.cpp',
         'stack_master/config/NUC2/l1_params.yaml')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--race-stack', type=Path, required=True)
    parser.add_argument('--work-dir', type=Path, default=REPO/'mppi_noise/runs/screen')
    args = parser.parse_args()
    stack = args.race_stack.resolve()
    target = args.work_dir.resolve()/'native'
    if target == stack or stack in target.parents:
        raise ValueError('Build directory must be outside race_stack')
    target.mkdir(parents=True, exist_ok=True)
    original = {name: digest(stack/name) for name in FILES}
    for name in FILES:
        (target/name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(stack/name, target/name)
    patch_source = REPO/'patches/cpp_pp.patch'
    # Windows checkouts may contain CRLF; normalize only the private build copy.
    patch = target/'main_cpp.patch'
    patch.write_bytes(patch_source.read_bytes().replace(b'\r\n', b'\n'))
    common = ['git', 'apply', '--include=controller_cpp/**',
              '--include=stack_master/config/NUC2/l1_params.yaml']
    # Apply paths relative to this private directory even when it is inside an
    # ignored runs/ directory of a Git checkout. Never discover an ancestor repo.
    git_env = os.environ.copy()
    git_env['GIT_CEILING_DIRECTORIES'] = str(target.parent)
    git_env.pop('GIT_DIR', None)
    git_env.pop('GIT_WORK_TREE', None)
    check = subprocess.run([*common, '--check', str(patch)], cwd=target,
                           capture_output=True, text=True, env=git_env)
    if check.returncode == 0:
        subprocess.run([*common, str(patch)], cwd=target, check=True, env=git_env)
    else:
        reverse = subprocess.run([*common, '--reverse', '--check', str(patch)],
                                 cwd=target, capture_output=True, text=True, env=git_env)
        if reverse.returncode:
            raise RuntimeError('Course PP matches neither the patch base nor the patched version: '+check.stderr)

    source = target/'controller_cpp/src/pp.cpp'
    text = source.read_text()
    for token in ('constexpr double max_lat_acc = 4.8;', 'constexpr double brake_decel = 2.2;'):
        if text.count(token) != 1:
            raise ValueError('Re-audit the changed team CPP patch before rebuilding: '+token)
    readme = target/'readme_pp.cpp'
    readme.write_text(text.replace('constexpr double max_lat_acc = 4.8;',
                                  'constexpr double max_lat_acc = 16.0;')
                         .replace('constexpr double brake_decel = 2.2;',
                                  'constexpr double brake_decel = 3.0;'))
    import yaml
    params = yaml.safe_load((target/FILES[-1]).read_text())
    params['controller']['ros__parameters'].update(m_l1=.4, lat_err_coeff=0.)
    (target/'readme_l1_params.yaml').write_text(yaml.safe_dump(params))
    for cpp, output in ((source, 'libteam_pp.so'), (readme, 'libteam_pp_readme.so')):
        subprocess.run(['g++', '-O3', '-std=c++17', '-shared', '-fPIC', '-I',
                        str(target/'controller_cpp/include'), str(cpp),
                        str(Path(__file__).with_name('native_pp.cpp')), '-o',
                        str(target/output)], check=True)
    after = {name: digest(stack/name) for name in FILES}
    if original != after:
        raise RuntimeError('Course source changed during build')
    metadata = {
        'original_source_sha256': original, 'patch_sha256': digest(patch),
        'patch_checkout_sha256': digest(patch_source),
        'main': {'max_lat_acc': 4.8, 'brake_decel': 2.2, 'm_l1': .35, 'lat_err_coeff': .1},
        'readme': {'max_lat_acc': 16., 'brake_decel': 3., 'm_l1': .4, 'lat_err_coeff': 0.},
        'scope': 'Compiled C++ class, no ROS transport. README scalars are an experiment profile; they do not reconstruct the absent t148 model.',
        'source_sha256': {str(p.relative_to(target)): digest(p) for p in (source, readme)},
    }
    (target/'profiles.json').write_text(json.dumps(metadata, indent=2))
    print('Built both isolated C++ PP profiles. Original race_stack files unchanged.')


if __name__ == '__main__':
    main()
