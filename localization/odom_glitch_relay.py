#!/usr/bin/env python3
"""Test tool: inject forward odometry jumps into the EKF output the particle filter reads.

On the laptop the simulator sometimes advances one 10 ms step while the wall-clock stamp moves
30 ms; the EKF then integrates 2-3x the real distance (12-20 cm at 6 m/s) in one update. This relay
republishes /early_fusion/odom as /glitch/odom with such a jump added every `period` s on average
(the extra distance accumulates along the heading, as the EKF's own over-integration would).
Only for replay tests: run the particle filter with -p odometry_topic:=/glitch/odom.

Usage: odom_glitch_relay.py [--period 4] [--min 0.12] [--max 0.25] [--seed 0]
"""
# 양진우 담당 (측위 시험 도구)
import argparse
import math

import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node


class Relay(Node):
    def __init__(self, a):
        super().__init__('odom_glitch_relay')
        self.a = a
        self.rng = np.random.default_rng(a.seed)
        self.off_x = self.off_y = 0.0
        self.next_t = None
        self.count = 0
        self.pub = self.create_publisher(Odometry, '/glitch/odom', 10)
        self.create_subscription(Odometry, '/early_fusion/odom', self.cb, 10)

    def cb(self, m):
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        if self.next_t is None:
            self.next_t = t + self.rng.exponential(self.a.period)
        q = m.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        if t >= self.next_t and abs(m.twist.twist.linear.x) > 2.0:
            d = self.rng.uniform(self.a.min, self.a.max)
            self.off_x += d * math.cos(yaw)
            self.off_y += d * math.sin(yaw)
            self.count += 1
            self.get_logger().info(f'glitch #{self.count}: +{d:.2f} m at t={t:.2f}')
            self.next_t = t + self.rng.exponential(self.a.period)
        m.pose.pose.position.x += self.off_x
        m.pose.pose.position.y += self.off_y
        self.pub.publish(m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--period', type=float, default=4.0)
    ap.add_argument('--min', type=float, default=0.12)
    ap.add_argument('--max', type=float, default=0.25)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    rclpy.init()
    rclpy.spin(Relay(a))


if __name__ == '__main__':
    main()
