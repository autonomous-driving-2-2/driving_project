"""시뮬레이터 + 측위 + 장애물/기록 + 상태 머신 + MPPI 플래너 + student 를 한 번에 띄운다.

    source ~/gtfree_ws/install/setup.bash          # ROS + race_stack + GT 없는 측위 overlay 를 한 번에
    ros2 launch ~/forza_ws/forza_sim.launch.py      # berlin, seed 2026, 장애물 4개
    ros2 launch ~/forza_ws/forza_sim.launch.py seed:=7 num_obstacles:=5
    ros2 launch ~/forza_ws/forza_sim.launch.py --show-args   # 인자 목록

일부만 띄우기 (터미널을 나눠 띄울 때):
    ... with_race_manager:=false with_driver:=false   # 시뮬레이터 + 측위만
    ... with_sim:=false with_driver:=false            # 장애물 + 기록만
    ... with_sim:=false with_race_manager:=false      # 상태 머신 + 플래너 + student 만

랩 기록은 ~/forza_ws/race_result/ 에 남는다 (어느 폴더에서 실행해도 같음).
"""
import os
from pathlib import Path

from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription,
                            OpaqueFunction, TimerAction)
from launch.launch_description_sources import AnyLaunchDescriptionSource
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory

W = Path(__file__).resolve().parent          # ~/forza_ws

ARGS = [
    ('map', 'berlin', '지도 (stack_master/maps 아래 폴더 이름)'),
    ('seed', '2026', '장애물 배치 seed (0 이상이면 재현, -1 이면 매번 랜덤)'),
    ('num_obstacles', '4', '한 바퀴 장애물 개수'),
    ('pose_source', 'pf', '주행에 쓰는 위치: pf (파티클 필터) | gt (비교용, 레이스 금지)'),
    ('odom_source', 'model', '주행에 쓰는 속도: model (구동 명령 + IMU, EKF) | gt (비교용)'),
    ('plot', 'true', '랩 기록 창 띄우기'),
    ('student', str(W / 'share_student' / 'student_rl_g7_a15.pt'), 'student 체크포인트'),
    ('checkpoint', '', '플래너 체크포인트 (비우면 mppi_base_planner/checkpoint.pt)'),
    ('planner_hz', '0', '플래너 주기 [Hz] (0 = 학습 주기 20 Hz)'),
    ('with_sim', 'true', '시뮬레이터 + 측위'),
    ('with_race_manager', 'true', '장애물 + 랩 기록'),
    ('with_driver', 'true', '상태 머신 + MPPI 플래너 + student'),
]


def _setup(context):
    a = {k: context.perform_substitution(_sub(k)) for k, _, _ in ARGS}
    on = lambda k: a[k].lower() in ('true', '1', 'yes')
    # race_manager 의 scorer·report 는 ./race_result 를 쓰므로 실행 폴더를 ~/forza_ws 로 고정
    os.chdir(W)
    actions = []

    if on('with_sim'):
        actions.append(IncludeLaunchDescription(
            AnyLaunchDescriptionSource(os.path.join(
                get_package_share_directory('stack_master'), 'launch', 'base_system_launch.xml')),
            launch_arguments={'map_name': a['map'], 'pose_source': a['pose_source'],
                              'odom_source': a['odom_source']}.items()))
    wait = 6.0 if on('with_sim') else 0.0   # 시뮬레이터·지도가 뜰 시간

    if on('with_race_manager'):
        actions.append(TimerAction(period=wait, actions=[IncludeLaunchDescription(
            AnyLaunchDescriptionSource(os.path.join(
                get_package_share_directory('race_manager'), 'launch', 'race_manager_launch.xml')),
            launch_arguments={'map_name': a['map'], 'seed': a['seed'],
                              'num_obstacles': a['num_obstacles'], 'plot': a['plot']}.items())]))

    if on('with_driver'):
        sm_params = os.path.join(get_package_share_directory('stack_master'),
                                 'config', 'state_machine_params.yaml')
        planner = ['python3', 'ros_node.py', '--map', a['map'], '--samples', '0',
                   '--rate', a['planner_hz']] + (['--checkpoint', a['checkpoint']] if a['checkpoint'] else [])
        student = ['python3', 'student_node.py', '--imu-mode', 'vr', '--checkpoint', a['student']]
        actions.append(TimerAction(period=wait, actions=[Node(
            package='state_machine', executable='state_machine', name='state_machine',
            parameters=[sm_params, {'mode': 'timetrials'}],
            remappings=[('/local_waypoints', '/state_machine/local_waypoints')])]))
        actions.append(TimerAction(period=wait + 2.0, actions=[
            ExecuteProcess(cmd=planner, cwd=str(W / 'mppi_base_planner'), name='mppi_planner',
                           output='screen'),
            ExecuteProcess(cmd=student, cwd=str(W / 'controller' / 'learned'), name='student',
                           output='screen'),
        ]))
    return actions


def _sub(name):
    from launch.substitutions import LaunchConfiguration
    return LaunchConfiguration(name)


def generate_launch_description():
    return LaunchDescription(
        [DeclareLaunchArgument(k, default_value=d, description=h) for k, d, h in ARGS]
        + [OpaqueFunction(function=_setup)])
