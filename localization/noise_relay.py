#!/usr/bin/env python3
"""TEST TOOL: corrupt the wheel odometry and IMU the EKF reads, to rehearse the
sensor noise the final evaluation adds (its size is not published).

Publishes /noisy/odom and /noisy/imu from /car_state/odom_GT (the simulator's
odometry stream, of which the EKF uses only the twist) and /vesc/sensors/imu/raw.
Run an EKF pointed at the noisy topics instead of the stock one; see
run_noise_test.sh. Nothing here is part of the race launch.

Noise per level (vx scale error and gyro bias are drawn once per run):
  vx  = vx * (1 + scale) + N(0, sv)        vy = vy + N(0, sv / 2)
  wz  = wz + bias + N(0, sw)               yaw = yaw + integral(bias) + N(0, syaw)
"""
import argparse
import math

import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import Imu

LEVELS = {
    #        sv     scale   sw     bias   syaw
    'none': (0.00, 0.00, 0.000, 0.000, 0.000),
    'low':  (0.05, 0.02, 0.020, 0.005, 0.005),
    'mid':  (0.15, 0.05, 0.050, 0.010, 0.010),
    'high': (0.30, 0.10, 0.100, 0.030, 0.020),
}


def yaw_of(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class NoiseRelay(Node):
    def __init__(self, level, seed):
        super().__init__('noise_relay')
        self.rng = np.random.default_rng(seed)
        self.sv, scale, self.sw, bias, self.syaw = LEVELS[level]
        self.scale = self.rng.uniform(-scale, scale)
        self.bias = self.rng.choice([-1.0, 1.0]) * bias
        self.yaw_drift = 0.0
        self.last_imu_t = None
        self.odom_pub = self.create_publisher(Odometry, '/noisy/odom', 10)
        self.imu_pub = self.create_publisher(Imu, '/noisy/imu', 10)
        self.create_subscription(Odometry, '/car_state/odom_GT', self.on_odom, 10)
        self.create_subscription(Imu, '/vesc/sensors/imu/raw', self.on_imu, 10)
        self.get_logger().info(f'level {level}: vx scale {self.scale:+.3f}, gyro bias {self.bias:+.4f} rad/s')

    def on_odom(self, m):
        tw = m.twist.twist.linear
        tw.x = tw.x * (1.0 + self.scale) + self.rng.normal(0.0, self.sv)
        tw.y = tw.y + self.rng.normal(0.0, self.sv / 2.0)
        # The EKF only fuses the twist; drop the pose so nothing downstream can use it.
        m.pose.pose.position.x = m.pose.pose.position.y = 0.0
        m.pose.pose.orientation.x = m.pose.pose.orientation.y = m.pose.pose.orientation.z = 0.0
        m.pose.pose.orientation.w = 1.0
        self.odom_pub.publish(m)

    def on_imu(self, m):
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        if self.last_imu_t is not None and 0.0 < t - self.last_imu_t < 0.5:
            self.yaw_drift += self.bias * (t - self.last_imu_t)
        self.last_imu_t = t
        m.angular_velocity.z += self.bias + self.rng.normal(0.0, self.sw)
        yaw = yaw_of(m.orientation) + self.yaw_drift + self.rng.normal(0.0, self.syaw)
        m.orientation.x = m.orientation.y = 0.0
        m.orientation.z, m.orientation.w = math.sin(0.5 * yaw), math.cos(0.5 * yaw)
        self.imu_pub.publish(m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--level', choices=sorted(LEVELS), default='mid')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    rclpy.init()
    rclpy.spin(NoiseRelay(a.level, a.seed))


if __name__ == '__main__':
    main()
