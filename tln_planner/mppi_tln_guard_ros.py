"""Single ROS drive owner for the frozen local dynamic MPPI/TLN supervisor.

Use instead of all other drive controllers. Offline simulation performance is
not a guarantee of wall-clock timing. This node reports plan age and timing.
"""
import argparse,json,math,threading,time,multiprocessing
from collections import deque
from pathlib import Path
import numpy as np
import yaml
import rclpy
from rclpy.node import Node
from rclpy.callback_groups import ReentrantCallbackGroup,MutuallyExclusiveCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.qos import qos_profile_sensor_data
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan
from ackermann_msgs.msg import AckermannDriveStamped
from std_msgs.msg import String
from mppi_tln_bridge import MppiDriver
from tln_policy import Policy,BASE
from paths import RACE_STACK,SELECTION
from lidar_dynamic_guard import DynamicGuard


def planning_worker(connection):
    """Keep MPPI Python/Torch work out of the sensor/control process's GIL."""
    m=MppiDriver();connection.send({'ready':True,'hist_len':m.world.hist_len})
    try:
        while True:
            packet=connection.recv()
            if packet is None:break
            start=time.monotonic();m.hist=deque(packet['history'],maxlen=m.world.hist_len)
            command=m.propose(packet['pose'],packet['odom'][:2],float(packet['odom'][2]),packet['scan'],packet['now'])
            connection.send({'command':command,'input_time':packet['now'],'planning_ms':(time.monotonic()-start)*1000})
    except EOFError:pass
    finally:connection.close()


class GuardedPlanner(Node):
    def __init__(self,args):
        super().__init__('mppi_tln_guarded');self.args=args
        cfg=json.loads(Path(args.selection).read_text())['selected_config']
        assert cfg['family']=='dynamic'
        params=yaml.safe_load(Path(args.vehicle_params).read_text())
        self.tln=Policy(BASE,'original');self.guard=DynamicGuard(params,cfg)
        # Compile before creating subscriptions, without consuming a live input.
        self.guard.command(np.full(1080,10.),0.,0.,(0.,0.),(0.,3.));self.guard.reset()
        self.lock=threading.RLock();self.scan=self.pose=self.odom=None;self.received={}
        self.history=deque([(0.,0.)]*3,maxlen=3)
        context=multiprocessing.get_context('spawn');self.connection,child=context.Pipe()
        self.worker=context.Process(target=planning_worker,args=(child,),daemon=True);self.worker.start();child.close()
        self.worker_ready=False;self.worker_busy=False;self.have_main=False
        self.latest=(0.,0.);self.plan_at=-1e6;self.command=(0.,0.);self.frame=0;self.drives=0
        self.last_tick=None;self.tick_intervals=[];self.planning_ms=[];self.status={}
        sensors=ReentrantCallbackGroup();self.sensor_group=sensors
        self.control_group=MutuallyExclusiveCallbackGroup();self.planning_group=MutuallyExclusiveCallbackGroup()
        self.create_subscription(LaserScan,args.scan_topic,self.on_scan,qos_profile_sensor_data,callback_group=sensors)
        self.create_subscription(PoseStamped,args.pose_topic,self.on_pose,10,callback_group=sensors)
        self.create_subscription(Odometry,args.odom_topic,self.on_odom,10,callback_group=sensors)
        self.pub=self.create_publisher(AckermannDriveStamped,args.drive_topic,10)
        self.diag=self.create_publisher(String,'/mppi_tln_guard/diagnostics',10)
        self.create_timer(.05,self.plan,callback_group=self.planning_group)
        self.create_timer(.01,self.control,callback_group=self.control_group)

    def on_scan(self,msg):
        if len(msg.ranges)!=1080:return
        with self.lock:self.scan=np.asarray(msg.ranges,np.float64);self.received['scan']=time.monotonic()

    def on_pose(self,msg):
        p,q=msg.pose.position,msg.pose.orientation
        yaw=math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z))
        with self.lock:self.pose=np.array([p.x,p.y,yaw]);self.received['pose']=time.monotonic()

    def on_odom(self,msg):
        t=msg.twist.twist
        with self.lock:self.odom=np.array([t.linear.x,t.linear.y,t.angular.z]);self.received['odom']=time.monotonic()

    def plan(self):
        start=time.monotonic()
        with self.lock:
            if not self.worker_ready or self.worker_busy:return
            if any(x is None for x in [self.scan,self.pose,self.odom]):return
            if any(start-self.received[k]>.15 for k in ['scan','pose','odom']):return
            packet={'pose':self.pose.copy(),'odom':self.odom.copy(),'scan':self.scan.copy(),
                    'history':list(self.history),'now':start}
            self.connection.send(packet);self.worker_busy=True

    def control(self):
        now=time.monotonic()
        with self.lock:
            while self.connection.poll():
                reply=self.connection.recv()
                if reply.get('ready'):
                    self.worker_ready=True
                    self.history=deque([(0.,0.)]*reply['hist_len'],maxlen=reply['hist_len'])
                else:
                    self.latest=tuple(reply['command']);self.plan_at=reply['input_time'];self.planning_ms.append(reply['planning_ms'])
                    self.worker_busy=False
                    if now-self.plan_at<=.15:self.have_main=True
            if self.scan is None or self.odom is None:return
            scan=self.scan.copy();odom=self.odom.copy();main=self.latest
            ages={k:now-self.received.get(k,-1e6) for k in ['scan','odom','pose']};plan_age=now-self.plan_at
        if self.last_tick is not None:self.tick_intervals.append(now-self.last_tick)
        self.last_tick=now
        if not self.have_main:
            self.command=(0.,0.);self.status={'choice':'waiting_for_first_fresh_main_plan'}
        elif ages['scan']>.1 or ages['odom']>.15:
            self.command=(0.,0.);self.status={'choice':'stop_stale_local_sensor'}
        else:
            td,tv,_=self.tln.command(scan)
            self.guard.observe(odom[0],odom[2])
            if self.frame%5==0:
                # Stale localization/plans cannot nominate a trustworthy main
                # action. TLN is still filtered with local LiDAR/dynamics.
                proposal=main if ages['pose']<=.15 and plan_age<=.15 else (td,tv)
                self.command=self.guard.command(scan,odom[0],odom[2],proposal,(td,tv))
                self.status=dict(self.guard.last_info)
                if proposal!=main:self.status['main_unavailable']=True
        self.guard.commit(*self.command)
        if self.frame%5==0:
            with self.lock:self.history.append((self.command[1],self.command[0]))
        msg=AckermannDriveStamped();msg.header.frame_id='base_link';msg.header.stamp=self.get_clock().now().to_msg()
        msg.drive.steering_angle=float(self.command[0]);msg.drive.speed=float(self.command[1]);self.pub.publish(msg)
        self.drives+=1
        if self.frame%10==0:
            report={'guard':self.status,'command':self.command,'input_age_s':ages,'plan_age_s':plan_age,
                'drive_count':self.drives,'control_interval_p50_ms':None if len(self.tick_intervals)<2 else float(np.median(self.tick_intervals[-100:])*1000),
                'planning_p95_ms':None if not self.planning_ms else float(np.percentile(self.planning_ms[-100:],95))}
            d=String();d.data=json.dumps(report);self.diag.publish(d)
        self.frame+=1

    def close_worker(self):
        self.connection.close()
        if self.worker.is_alive():self.worker.terminate();self.worker.join(timeout=5)


def main():
    p=argparse.ArgumentParser();p.add_argument('--selection',default=str(SELECTION))
    p.add_argument('--vehicle-params',default=str(RACE_STACK/'stack_master/config/SIM/sim_params.yaml'))
    p.add_argument('--scan-topic',default='/scan');p.add_argument('--pose-topic',default='/car_state/pose_GT')
    p.add_argument('--odom-topic',default='/car_state/odom_GT');p.add_argument('--drive-topic',default='/drive')
    args=p.parse_args();rclpy.init();node=GuardedPlanner(args);executor=MultiThreadedExecutor(num_threads=3);executor.add_node(node)
    try:executor.spin()
    except KeyboardInterrupt:pass
    finally:
        executor.shutdown();msg=AckermannDriveStamped();msg.drive.speed=0.;node.pub.publish(msg);node.close_worker();node.destroy_node();rclpy.shutdown()


if __name__=='__main__':main()
