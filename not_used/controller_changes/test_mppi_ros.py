import math
import os
import signal
import subprocess
import time
from pathlib import Path
os.environ['ROS_DOMAIN_ID']='91'
os.environ['ROS_LOCALHOST_ONLY']='1'
import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan
from f110_msgs.msg import WpntArray, Wpnt
from ackermann_msgs.msg import AckermannDriveStamped

rclpy.init()
node=rclpy.create_node('mppi_regression')
latest=[]
odom_topic=os.environ.get('TEST_ODOM_TOPIC','/car_state/odom')
node.create_subscription(AckermannDriveStamped,'/drive',lambda m:latest.append(m.drive.speed),10)
publishers={name:node.create_publisher(kind,name,10) for name,kind in [
    ('/local_waypoints',WpntArray),('/car_state/pose',PoseStamped),
    (odom_topic,Odometry),('/scan',LaserScan)]}
path=WpntArray();path.header.frame_id='map'
for i in range(6):
    w=Wpnt();w.x_m=float(i);w.vx_mps=2.;path.wpnts.append(w)
pose=PoseStamped();pose.header.frame_id='map';pose.pose.orientation.w=1.
odom=Odometry()
scan=LaserScan();scan.header.frame_id='laser';scan.angle_min=-2.35
scan.angle_increment=4.7/1079;scan.range_min=0.01;scan.range_max=30.
scan.ranges=[float('inf')]*1080
def run(seconds, publish_path=False, sensors=False):
    deadline=time.monotonic()+seconds
    while time.monotonic()<deadline:
        if publish_path: publishers['/local_waypoints'].publish(path)
        if sensors:
            publishers['/car_state/pose'].publish(pose)
            publishers[odom_topic].publish(odom)
            publishers['/scan'].publish(scan)
        rclpy.spin_once(node,timeout_sec=0.05)
log=open('/tmp/test_mppi_ros.log','w')
proc=subprocess.Popen(['ros2','run','controller_cpp','mppi_controller_node','--ros-args',
                      '-p','odom_topic:='+odom_topic,'-p','estimate_slip_from_pose:='+
                      ('true' if odom_topic.endswith('_GT') else 'false')],
                      stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
try:
    run(2)
    assert latest and latest[-1]==0,'Missing-input stop failed'
    latest.clear();run(2,True,True)
    assert any(v>0 for v in latest),'Fresh inputs did not produce a command'
    latest.clear();run(1.3,False,True)
    assert latest and latest[-1]==0,'Stale path did not stop'
    latest.clear();run(1,True,True)
    assert any(v>0 for v in latest),'Did not recover from stale path'
    scan.ranges=[0.2]*1080
    latest.clear();run(3,True,True)
    assert latest and min(latest)>=0,'Blocked vehicle emitted reverse command'
    for w in path.wpnts:w.vx_mps=0.
    latest.clear();run(.8,True,True)
    assert latest and latest[-1]==0 and min(latest)>=0,'Explicit stop/forward-only failed'
    scan.ranges=[0.2]*1080
    latest.clear();run(3,True,True)
    assert latest and min(latest)>=0,'Blocked vehicle emitted reverse command'
    for w in path.wpnts:w.vx_mps=0.
    latest.clear();run(.8,True,True)
    assert latest and latest[-1]==0 and min(latest)>=0,'Explicit stop/forward-only failed'
    path.wpnts[0].x_m=float('nan')
    run(0.6,True,True)
    assert latest[-1]==0,'Invalid path did not stop'
    print('PASS missing-input stop, fresh-input drive, stale-path stop, stale-input recovery, blocked/zero-path forward-only, NaN rejection')
finally:
    os.killpg(proc.pid,signal.SIGINT)
    proc.wait(timeout=10)
    log.close();node.destroy_node();rclpy.shutdown()
