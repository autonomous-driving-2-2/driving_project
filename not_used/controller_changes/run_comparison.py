import os
os.environ.update(ROS_DOMAIN_ID='89', ROS_LOCALHOST_ONLY='1',
                  QT_QPA_PLATFORM='offscreen', MPLBACKEND='Agg')
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rcl_interfaces.srv import GetParameters
from sensor_msgs.msg import LaserScan
from f110_msgs.msg import WpntArray
from rclpy.qos import qos_profile_sensor_data
from nav_msgs.msg import Odometry
from geometry_msgs.msg import PoseWithCovarianceStamped
from ackermann_msgs.msg import AckermannDriveStamped
from std_msgs.msg import Int32, String

label = sys.argv[1]
trial_limit_s = float(sys.argv[3]) if len(sys.argv)>3 else 160.0
target_laps = int(sys.argv[2]) if len(sys.argv) > 2 else 6
base = Path('/home/misys/team_pp_test')
out = Path('/home/misys/team_pp_test/controller_trials') / label
out.mkdir(parents=True, exist_ok=False)
sources = ['mppi_planner/forward_lattice.py','mppi_planner/kinematic_path.py','mppi_planner/tracking_speed.py','mppi_planner/path_guard.py', 'mppi_planner/planner.py', 'mppi_planner/environment.py','controller_cpp/include/clearance_grid.hpp', 'controller_cpp/launch/mppi_controller_launch.xml', 'mppi_planner/ros_node.py', 'mppi_planner/config.yaml','controller_cpp/include/mppi_tracker.hpp', 'controller_cpp/src/mppi_controller_node.cpp', 'controller_cpp/src/pp.cpp', 'controller_cpp/include/pp.hpp',
           'controller_cpp/src/controller_manager_cpp.cpp',
           'stack_master/config/NUC2/l1_params.yaml',
           'stack_master/config/SIM/sim_params.yaml',
           'stack_master/maps/berlin/speed_scaling.yaml',
           'stack_master/maps/berlin/global_waypoints.json']
hashes = {}
for rel in sources:
    data = (base / rel).read_bytes()
    hashes[rel] = hashlib.sha256(data).hexdigest()
    dest = out / 'source' / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
binary = base/'install/controller_cpp/lib/controller_cpp/' / ('controller_manager_cpp' if label.startswith('pp_') else 'mppi_controller_node')
(out / 'manifest.json').write_text(json.dumps(dict(label=label, source_sha256=hashes,
    binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
    start_waypoint_index=0,
    map='berlin', pose_source='gt', domain=89, obstacles=9, seed=2026,
    target_laps=target_laps, trial_limit_s=trial_limit_s, exclude_first_scored_lap=True,
    lap_clock='original race_manager scorer time.monotonic wall clock',
    rviz='QT_QPA_PLATFORM=offscreen'), indent=2))
waypoints = json.loads((base / sources[-1]).read_text())['global_traj_wpnts_iqp']['wpnts']
xy = np.array([[w['x_m'], w['y_m']] for w in waypoints])
a = xy[:-1]
segments = xy[1:] - a
length2 = np.maximum(np.sum(segments**2, axis=1), 1e-12)
processes, logs = [], []
def start(name, command):
    f = (out / (name + '.log')).open('w')
    logs.append(f)
    proc = subprocess.Popen(command, cwd=base, stdout=f, stderr=subprocess.STDOUT,
                            start_new_session=True, env=os.environ.copy())
    processes.append((name, proc))
    print('START', label, name, proc.pid, flush=True)
    return proc

rclpy.init()
node = Node('pp_trial_recorder')
state = dict(lap=0, odom=None, drive=None, collision='none', last_sample=0,
             odom_count=0, drive_count=0, recording=False)
snapshot={}
node.create_subscription(WpntArray,'/local_waypoints',lambda m:snapshot.update(path=[[w.x_m,w.y_m,w.vx_mps] for w in m.wpnts]),10)
node.create_subscription(LaserScan,'/scan',lambda m:snapshot.update(scan=dict(ranges=list(m.ranges),angle_min=m.angle_min,angle_increment=m.angle_increment,range_min=m.range_min,range_max=m.range_max)),qos_profile_sensor_data)
node.create_subscription(Odometry,'/car_state/odom',lambda m:snapshot.update(odom=[m.twist.twist.linear.x,m.twist.twist.linear.y,m.twist.twist.angular.z]),10)
datafile = (out / 'telemetry.csv').open('w', newline='')
writer = csv.writer(datafile)
writer.writerow(['wall_time','lap_completed','x','y','yaw','speed','command_speed',
                 'command_steer','path_error','heading_error','nearest_segment'])

def odom_cb(msg):
    state['odom'] = msg
    state['odom_count'] += 1
    now = time.monotonic()
    if not state['recording'] or now - state['last_sample'] < 0.019:
        return
    state['last_sample'] = now
    p, q = msg.pose.pose.position, msg.pose.pose.orientation
    yaw = math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))
    point = np.array([p.x,p.y])
    fraction = np.clip(np.sum((point-a)*segments, axis=1)/length2, 0, 1)
    projections = a + fraction[:,None] * segments
    d2 = np.sum((point-projections)**2, axis=1)
    idx = int(np.argmin(d2))
    heading = math.atan2(segments[idx,1],segments[idx,0])
    err = math.atan2(math.sin(yaw-heading),math.cos(yaw-heading))
    cmd = state['drive']
    writer.writerow([now,state['lap'],p.x,p.y,yaw,msg.twist.twist.linear.x,
                     cmd.drive.speed if cmd else 0,
                     cmd.drive.steering_angle if cmd else 0,
                     math.sqrt(d2[idx]),err,idx])
def drive_cb(msg):
    state['drive'] = msg
    state['drive_count'] += 1
def lap_cb(msg):
    if msg.data != state['lap']:
        state['lap'] = msg.data
        print('LAP', label, msg.data, flush=True)
def collision_cb(msg):
    state['collision'] = msg.data
node.create_subscription(Odometry,'/car_state/odom_GT',odom_cb,10)
node.create_subscription(AckermannDriveStamped,'/drive',drive_cb,10)
node.create_subscription(Int32,'/sim/lap_count',lap_cb,10)
node.create_subscription(String,'/sim/collision',collision_cb,10)
reset_pub = node.create_publisher(PoseWithCovarianceStamped,'/initialpose',10)
client = node.create_client(GetParameters,'/global_parameters/get_parameters')

def spin_for(seconds):
    deadline=time.monotonic()+seconds
    while time.monotonic()<deadline:
        rclpy.spin_once(node,timeout_sec=0.02)

status='incomplete'
try:
    start('base', ['ros2','launch','stack_master','base_system_launch.xml',
                   'map_name:=berlin','pose_source:=gt'])
    deadline=time.monotonic()+40
    while time.monotonic()<deadline and (state['odom'] is None or not client.service_is_ready()):
        rclpy.spin_once(node,timeout_sec=0.1)
    assert state['odom'] is not None and client.service_is_ready(), 'base not ready'
    # Same on-raceline starting point for every trial, before starting controller/scorer.
    wp=waypoints[0]
    pose=PoseWithCovarianceStamped()
    pose.header.frame_id='map'
    pose.pose.pose.position.x=wp['x_m']
    pose.pose.pose.position.y=wp['y_m']
    pose.pose.pose.orientation.z=math.sin(wp['psi_rad']/2)
    pose.pose.pose.orientation.w=math.cos(wp['psi_rad']/2)
    for _ in range(3):
        pose.header.stamp=node.get_clock().now().to_msg()
        reset_pub.publish(pose)
        spin_for(0.3)
    spin_for(1)
    start('race', ['ros2','launch','race_manager','race_manager_launch.xml',
                   'map_name:=berlin','seed:=2026','num_obstacles:=9','plot:=false',
                   'log_dir:=' + str(out / 'race')])
    spin_for(1.5)
    state['recording']=True
    start('planner', ['python3','/home/misys/team_pp_test/mppi_planner/ros_node.py','--cpp-pp',
                      '--race-stack','/home/misys/team_pp_test','--samples','0'])
    if label.startswith('pp_'):
        start('state', ['ros2','run','state_machine','state_machine','--ros-args',
             '-r','__node:=state_machine','--params-file',
             '/home/misys/team_pp_test/stack_master/config/state_machine_params.yaml',
             '-p','mode:=timetrials','-r','/local_waypoints:=/state_machine/local_waypoints'])
        spin_for(2)
        start('controller', ['ros2','launch','controller_cpp','controller_launch.xml','mode:=PP','LU_table:=SIM_linear'])
    else:
        start('controller', ['ros2','launch','controller_cpp','mppi_controller_launch.xml'])

    last_motion=time.monotonic()
    deadline=time.monotonic()+trial_limit_s
    while time.monotonic()<deadline:
        rclpy.spin_once(node,timeout_sec=0.02)
        if abs(state['odom'].twist.twist.linear.x)>0.03:
            last_motion=time.monotonic()
        if time.monotonic()-last_motion>12:
            status='stalled'; break
        if state['collision'] in ['wall','obstacle']:
            status='collision'
            spin_for(0.3)
            print('COLLISION',label,state['collision'],flush=True)
            break
        if state['lap']>=target_laps:
            status='completed'
            spin_for(0.1)
            break
    else:
        status='timeout'
except Exception as e:
    status='error: '+repr(e)
    print(status, flush=True)
finally:
    if state['odom'] is not None:
        o=state['odom'];p=o.pose.pose.position;q=o.pose.pose.orientation
        snapshot['pose']=[p.x,p.y,math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z))]
        snapshot['odom_gt']=[o.twist.twist.linear.x,o.twist.twist.linear.y,o.twist.twist.angular.z]
    if state['drive'] is not None:
        snapshot['command']=[state['drive'].drive.speed,state['drive'].drive.steering_angle]
    (out/'last_inputs.json').write_text(json.dumps(snapshot))
    for name,proc in reversed(processes):
        if proc.poll() is None:
            os.killpg(proc.pid,signal.SIGINT)
            try: proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid,signal.SIGTERM)
                try: proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid,signal.SIGKILL)
                    proc.wait()
    datafile.close()
    for log in logs: log.close()
    node.destroy_node()
    rclpy.shutdown()

summary={'label':label,'status':status,'odom_messages':state['odom_count'],
         'drive_messages':state['drive_count']}
racefiles=list((out/'race').glob('*.json'))
if racefiles:
    race=json.loads(racefiles[0].read_text())
    clean=[l['time'] for l in race['laps'] if l['lap']>1 and not l['total'] and not l['partial']]
    summary.update(lap_times=clean, collisions=race['collisions'],
                   mean_lap=float(np.mean(clean)) if clean else None,
                   best_lap=min(clean) if clean else None,
                   std_lap=float(np.std(clean)) if clean else None)
with (out/'telemetry.csv').open() as f:
    rows=list(csv.DictReader(f))
summary['recorded_samples']=len(rows)
summary['min_command_speed']=min([float(r['command_speed']) for r in rows] or [0.0])
summary['min_actual_speed']=min([float(r['speed']) for r in rows] or [0.0])
summary['negative_command_samples']=sum(float(r['command_speed'])<0 for r in rows)
summary['reverse_motion_samples']=sum(float(r['speed'])<-.05 for r in rows)
moving=[r for r in rows if float(r['speed'])>0.5]
if moving:
    summary['moving_path_rmse']=float(np.sqrt(np.mean([float(r['path_error'])**2 for r in moving])))
    summary['moving_path_max']=max(float(r['path_error']) for r in moving)
rows=[r for r in rows if 1<=int(r['lap_completed'])<target_laps]
if rows:
    errors=np.array([float(r['path_error']) for r in rows])
    headings=np.array([float(r['heading_error']) for r in rows])
    times=np.array([float(r['wall_time']) for r in rows])
    steer=np.array([float(r['command_steer']) for r in rows])
    summary.update(path_rmse=float(np.sqrt(np.mean(errors**2))),
                   path_p95=float(np.percentile(errors,95)),path_max=float(max(errors)),
                   heading_rmse_deg=float(np.sqrt(np.mean(headings**2))*180/math.pi),
                   steer_total_variation_per_sec=float(np.sum(np.abs(np.diff(steer)))/(times[-1]-times[0])),
                   mean_speed=float(np.mean([float(r['speed']) for r in rows])))
(out/'summary.json').write_text(json.dumps(summary,indent=2))
print('SUMMARY',json.dumps(summary),flush=True)
