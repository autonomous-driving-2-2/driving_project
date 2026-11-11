"""PP stack + TLN side by side; pp_tln_arbiter forwards one of them to /drive.

Use instead of terminal 2's head_to_head_launch.xml:
    ros2 launch /home/misys/forza_ws/tuning/view/pp_tln/pp_tln_launch.py

Same nodes as stack_master/head_to_head_launch.xml (ctrl_algo:=PP, overtake_mode:=spliner),
except that the controller node is started here directly so its /drive can be remapped to
/drive_pp (a group-level remap does not reach nodes of an included XML launch on Humble).
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import ExecuteProcess, IncludeLaunchDescription
from launch.launch_description_sources import AnyLaunchDescriptionSource
from launch_ros.actions import Node

HERE = os.path.dirname(os.path.abspath(__file__))


def generate_launch_description():
    share = get_package_share_directory
    sm_cfg = os.path.join(share('stack_master'), 'config')

    controller = Node(  # = controller_cpp/launch/controller_launch.xml with mode PP
        package='controller_cpp', executable='controller_manager_cpp', name='controller', output='screen',
        parameters=[{'mode': 'PP', 'LU_table': 'SIM_linear', 'mapping': False}],
        remappings=[('/drive', '/drive_pp')])
    state_machine = IncludeLaunchDescription(
        AnyLaunchDescriptionSource(os.path.join(share('state_machine'), 'launch', 'state_machine_launch.xml')),
        launch_arguments={'mode': 'head_to_head'}.items())
    spline = IncludeLaunchDescription(
        AnyLaunchDescriptionSource(os.path.join(share('spline_planner'), 'launch', 'spline_planner_launch.xml')))
    tracking = IncludeLaunchDescription(
        AnyLaunchDescriptionSource(os.path.join(share('perception'), 'launch', 'perception_launch.xml')),
        launch_arguments={'param_file': os.path.join(sm_cfg, 'opponent_tracker_params.yaml')}.items())
    detect = IncludeLaunchDescription(
        AnyLaunchDescriptionSource(os.path.join(share('perception_cpp'), 'launch', 'perception_launch.xml')),
        launch_arguments={'param_file': os.path.join(sm_cfg, 'opponent_tracker_params_cpp.yaml')}.items())
    tln = Node(package='ofc', executable='tln_inference', name='tln_inference', output='log',
               parameters=[{'drive_publish_enabled': True, 'drive_topic': '/drive_tln'}])
    arbiter = ExecuteProcess(cmd=['python3', os.path.join(HERE, 'pp_tln_arbiter.py')], output='screen')
    return LaunchDescription([controller, state_machine, spline, tracking, detect, tln, arbiter])
