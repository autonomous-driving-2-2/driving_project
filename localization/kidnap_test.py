#!/usr/bin/env python3
"""
Kidnapped-robot test for the particle filter (test tool, offline replay only).

At the given sim times, publish /initialpose at a wrong place: the raceline point
`--shift` metres along the track from the current estimate, with the raceline heading there.
The particle filter believes it and must notice and recover by itself (watchdog).
Also logs /pf/see_through (the watchdog's health signal) to a CSV.

Usage: kidnap_test.py --out health.csv --at 40 80 120 --shift 6 [--dyaw 0.8]
"""
# 이 스크립트는 양진우 담당 (측위 시험 도구, 실주행에는 쓰지 않음)
import argparse, csv
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import Float32
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
from rosgraph_msgs.msg import Clock
from f110_msgs.msg import WpntArray


class Kidnap(Node):
    def __init__(self, a):
        super().__init__('kidnap_test')
        self.a = a
        self.at = sorted(a.at)
        self.t0 = None
        self.now = None
        self.est = None
        self.wp = None
        self.f = open(a.out, 'w', newline='')
        self.w = csv.writer(self.f)
        self.w.writerow(['t', 'see_through', 'event'])
        self.create_subscription(Clock, '/clock', self.clock_cb, qos_profile_sensor_data)
        self.create_subscription(Float32, '/pf/see_through', self.health_cb, 10)
        self.create_subscription(PoseStamped, '/pf/viz/inferred_pose', self.est_cb, 10)
        self.create_subscription(WpntArray, '/global_waypoints', self.wp_cb, 1)
        self.pub = self.create_publisher(PoseWithCovarianceStamped, '/initialpose', 1)

    def wp_cb(self, m):
        if self.wp is None and len(m.wpnts) > 10:
            self.wp = np.array([[w.x_m, w.y_m, w.psi_rad, w.s_m] for w in m.wpnts])

    def est_cb(self, m):
        self.est = (m.pose.position.x, m.pose.position.y)

    def health_cb(self, m):
        if self.now is not None:
            self.w.writerow([f'{self.now:.3f}', f'{m.data:.3f}', ''])

    def clock_cb(self, m):
        t = m.clock.sec + m.clock.nanosec * 1e-9
        if self.t0 is None:
            self.t0 = t
        self.now = t - self.t0
        if self.at and self.now >= self.at[0] and self.est is not None and self.wp is not None:
            self.at.pop(0)
            i = int(np.argmin(np.hypot(self.wp[:, 0] - self.est[0], self.wp[:, 1] - self.est[1])))
            step = np.median(np.diff(self.wp[:, 3]))
            j = (i + int(round(self.a.shift / step))) % len(self.wp)
            x, y, psi, _ = self.wp[j]
            psi += self.a.dyaw
            msg = PoseWithCovarianceStamped()
            msg.header.frame_id = 'map'
            msg.pose.pose.position.x, msg.pose.pose.position.y = float(x), float(y)
            msg.pose.pose.orientation.z, msg.pose.pose.orientation.w = float(np.sin(psi / 2)), float(np.cos(psi / 2))
            self.pub.publish(msg)
            self.w.writerow([f'{self.now:.3f}', '', f'kidnap {x:.2f} {y:.2f}'])
            self.get_logger().info(f'kidnap at {self.now:.1f}s -> ({x:.2f}, {y:.2f})')
        self.f.flush()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True)
    p.add_argument('--at', type=float, nargs='*', default=[])
    p.add_argument('--shift', type=float, default=6.0)
    p.add_argument('--dyaw', type=float, default=0.0)   # heading error added to the kidnap pose [rad]
    a = p.parse_args()
    rclpy.init()
    n = Kidnap(a)
    try:
        rclpy.spin(n)
    except (KeyboardInterrupt, Exception):
        pass
    n.f.close()


if __name__ == '__main__':
    main()
