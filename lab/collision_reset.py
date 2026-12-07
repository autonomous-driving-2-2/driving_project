#!/usr/bin/env python3
"""Endurance-test helper: put the car back on the start pose after a collision or a long stop.

The race_manager stops the car for good on a collision and leaves restarting it to the
operator (/initialpose, which voids the lap in progress). For long runs (e.g. 100 laps) this
node plays that operator, so the run goes on and the collisions can be counted:

  * collision  : the simulator reports 'obstacle' or 'wall' on /sim/collision
                 -> wait --delay s, publish /initialpose at the simulator's start pose
  * stuck      : the localization speed (/car_state/odom) stays below --stuck-speed for
                 --stuck-s seconds without a collision (e.g. the controller holds in front of
                 an obstacle) -> same reset, counted separately
  * laps       : /sim/lap_count from the scorer; prints a line when --laps is reached

It reads no ground-truth topic and changes nothing in the simulator or the race_manager;
the scorer still counts every collision and voids the reset laps as usual. Test tool only,
not part of the driving stack.

  python3 collision_reset.py --laps 100
"""
import argparse
import json
import math
import time

import rclpy
from geometry_msgs.msg import PoseWithCovarianceStamped
from nav_msgs.msg import Odometry
from rcl_interfaces.srv import GetParameters
from rclpy.node import Node
from std_msgs.msg import Int32, String


class CollisionReset(Node):
    def __init__(self, a):
        super().__init__('collision_reset')
        self.a = a
        self.start = self.start_pose()
        self.pub = self.create_publisher(PoseWithCovarianceStamped, '/initialpose', 1)
        self.create_subscription(String, '/sim/collision', self.on_collision, 10)
        self.create_subscription(Odometry, '/car_state/odom', self.on_odom, 10)
        self.create_subscription(Int32, '/sim/lap_count', self.on_lap, 10)
        self.collisions = {'obstacle': 0, 'wall': 0}
        self.stucks = 0
        self.stucks_this_lap = 0      # the obstacles are re-drawn per lap, so a reset brings back the same layout
        self.laps = 0
        self.reset_at = None          # pending reset time (wall clock)
        self.confirm_at = None        # second /initialpose, after the scans show the new place
        self.quiet_until = 0.0        # ignore collisions/stops right after a reset
        self.moved = False
        self.slow_since = None
        self.events = []
        self.t0 = time.time()
        self.create_timer(0.1, self.tick)
        self.get_logger().info(
            f'start pose x={self.start[0]:.2f} y={self.start[1]:.2f} yaw={self.start[2]:.2f}; '
            f'target {a.laps} laps')

    def start_pose(self):
        """The simulator's own start pose (bridge parameters sx, sy, stheta)."""
        if self.a.x is not None:
            return (self.a.x, self.a.y, self.a.yaw)
        cli = self.create_client(GetParameters, '/bridge/get_parameters')
        if cli.wait_for_service(timeout_sec=5.0):
            fut = cli.call_async(GetParameters.Request(names=['sx', 'sy', 'stheta']))
            rclpy.spin_until_future_complete(self, fut, timeout_sec=5.0)
            if fut.result() is not None:
                return tuple(v.double_value for v in fut.result().values)
        self.get_logger().warn('could not read the bridge start pose; using (0, 0, 0)')
        return (0.0, 0.0, 0.0)

    def now(self):
        return time.time()

    def on_collision(self, msg):
        kind = msg.data
        if kind not in self.collisions or self.reset_at is not None or self.now() < self.quiet_until:
            return
        self.collisions[kind] += 1
        self.schedule('collision', kind)

    def on_odom(self, msg):
        v = math.hypot(msg.twist.twist.linear.x, msg.twist.twist.linear.y)
        t = self.now()
        if v > 1.0:
            self.moved = True
        if not self.moved or self.reset_at is not None or t < self.quiet_until:
            self.slow_since = None
            return
        if v < self.a.stuck_speed:
            self.slow_since = self.slow_since or t
            if t - self.slow_since > self.a.stuck_s:
                self.stucks += 1
                self.stucks_this_lap += 1
                self.schedule('stuck', f'{v:.2f} m/s for {self.a.stuck_s:.0f} s')
                if self.stucks_this_lap == 3:
                    self.get_logger().warn(
                        '== stuck 3 times in this lap: the same obstacle layout comes back after every '
                        'reset (it changes only with the lap). Stop and use another seed, or let it go on '
                        'to count the stops ==')
        else:
            self.slow_since = None

    def on_lap(self, msg):
        if msg.data == self.laps:
            return
        self.laps = msg.data
        self.stucks_this_lap = 0
        self.report(f'lap {self.laps}')
        if self.laps == self.a.laps:
            self.get_logger().warn(f'== {self.a.laps} laps reached: stop the run (Ctrl+C) ==')

    def schedule(self, what, detail):
        self.reset_at = self.now() + self.a.delay
        self.slow_since = None
        self.events.append({'t': round(self.now() - self.t0, 2), 'lap': self.laps,
                            'what': what, 'detail': detail})
        self.report(f'{what} ({detail}) -> back to the start in {self.a.delay:.1f} s')

    def tick(self):
        if self.confirm_at is not None and self.now() >= self.confirm_at:
            # The particle filter re-initializes on /initialpose with the latest scan, which at the
            # moment of the move can still be the one from before it; it then picks a wrong pose
            # (seen: 1.3 m off) and the car drives into a wall. Sending the same pose again once
            # fresh scans have arrived re-initializes it from the right view. The car has barely
            # moved by then, so the simulator's second reset is a no-op for the run.
            self.publish_start()
            self.confirm_at = None
        if self.reset_at is None or self.now() < self.reset_at:
            return
        self.publish_start()
        self.confirm_at = self.now() + self.a.confirm
        self.reset_at = None
        self.moved = False
        self.quiet_until = self.now() + self.a.quiet
        self.write()

    def publish_start(self):
        x, y, yaw = self.start
        m = PoseWithCovarianceStamped()
        m.header.frame_id = 'map'
        m.header.stamp = self.get_clock().now().to_msg()
        m.pose.pose.position.x, m.pose.pose.position.y = x, y
        m.pose.pose.orientation.z, m.pose.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        self.pub.publish(m)

    def report(self, head):
        c = self.collisions
        self.get_logger().info(
            f'{head} | laps {self.laps} | collisions {c["obstacle"] + c["wall"]} '
            f'(obstacle {c["obstacle"]}, wall {c["wall"]}) | stuck resets {self.stucks}')
        self.write()

    def write(self):
        with open(self.a.out, 'w') as f:
            json.dump({'laps': self.laps, 'collisions': dict(self.collisions,
                       total=sum(self.collisions.values())), 'stuck_resets': self.stucks,
                       'events': self.events}, f, indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--laps', type=int, default=100, help='announce when this many laps are done')
    ap.add_argument('--delay', type=float, default=1.0, help='seconds between the collision and the reset')
    ap.add_argument('--confirm', type=float, default=0.5,
                    help='seconds until the same pose is sent again (fresh scans for the localization)')
    ap.add_argument('--quiet', type=float, default=3.0, help='seconds after a reset with no new verdicts')
    ap.add_argument('--stuck-s', dest='stuck_s', type=float, default=10.0)
    ap.add_argument('--stuck-speed', dest='stuck_speed', type=float, default=0.3)
    ap.add_argument('--x', type=float, default=None, help='reset pose (default: simulator start pose)')
    ap.add_argument('--y', type=float, default=0.0)
    ap.add_argument('--yaw', type=float, default=0.0)
    ap.add_argument('--out', default='collision_reset.json')
    a = ap.parse_args()
    rclpy.init()
    node = CollisionReset(a)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.report('stopped')
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
