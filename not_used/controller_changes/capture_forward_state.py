import json,time,math
import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan
from ackermann_msgs.msg import AckermannDriveStamped
from f110_msgs.msg import WpntArray
from rclpy.qos import qos_profile_sensor_data
rclpy.init();n=rclpy.create_node('forward_snapshot');data={}
def pose(m):
    p=m.pose.position;q=m.pose.orientation
    data['pose']=[p.x,p.y,math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z))]
def odom(m,name):
    t=m.twist.twist;data[name]=[t.linear.x,t.linear.y,t.angular.z]
def scan(m):data['scan']=dict(ranges=list(m.ranges),angle_min=m.angle_min,angle_increment=m.angle_increment,range_min=m.range_min,range_max=m.range_max)
n.create_subscription(PoseStamped,'/car_state/pose',pose,10)
n.create_subscription(Odometry,'/car_state/odom',lambda m:odom(m,'odom'),10)
n.create_subscription(Odometry,'/car_state/odom_GT',lambda m:odom(m,'odom_gt'),10)
n.create_subscription(AckermannDriveStamped,'/drive',lambda m:data.update(command=[m.drive.speed,m.drive.steering_angle]),10)
n.create_subscription(WpntArray,'/local_waypoints',lambda m:data.update(path=[[p.x_m,p.y_m,p.vx_mps] for p in m.wpnts]),10)
n.create_subscription(LaserScan,'/scan',scan,qos_profile_sensor_data)
until=time.monotonic()+8
while time.monotonic()<until:rclpy.spin_once(n,timeout_sec=.05)
assert len(data)==6,data.keys()
json.dump(data,open('/tmp/forward_snapshot.json','w'))
print({k:v for k,v in data.items() if k not in ('scan','path')},'path points',len(data['path']))
n.destroy_node();rclpy.shutdown()
