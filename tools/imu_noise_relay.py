#!/usr/bin/env python3
"""시험 도구: IMU yaw rate 에만 노이즈를 넣어 /noisy/imu 로 다시 낸다 (평가 때 센서 노이즈 흉내, 크기는 비공개라 단계별).

  wz = wz + bias + N(0, sw)        bias 는 실행마다 한 번 (부호 무작위), 나머지 필드 (가속도·방향·시각) 는 그대로.
  단계 (#11_pp_tracking_mppi_safety localization/noise_relay.py 와 같은 크기):
    low  sw 0.02 rad/s, bias 0.005      mid  sw 0.05, bias 0.01      high  sw 0.10, bias 0.03
  python3 imu_noise_relay.py --level mid [--sw 0.05 --bias 0.01] [--seed 0]
"""
import argparse

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu

LEVELS = {'none': (0.0, 0.0), 'low': (0.02, 0.005), 'mid': (0.05, 0.01), 'high': (0.10, 0.03)}


class ImuNoise(Node):
    def __init__(self, sw, bias, seed, src, dst):
        super().__init__('imu_noise_relay')
        self.rng = np.random.default_rng(seed)
        self.sw, self.bias = sw, float(self.rng.choice([-1.0, 1.0])) * bias
        self.pub = self.create_publisher(Imu, dst, 20)
        self.create_subscription(Imu, src, self.on_imu, qos_profile_sensor_data)
        self.get_logger().info(f'{src} -> {dst}: yaw rate noise sd {self.sw} rad/s, bias {self.bias:+.4f} rad/s')

    def on_imu(self, m):
        m.angular_velocity.z += self.bias + self.rng.normal(0.0, self.sw)
        self.pub.publish(m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--level', choices=sorted(LEVELS), default='mid')
    ap.add_argument('--sw', type=float, default=None, help='yaw rate 노이즈 표준편차 [rad/s] (주면 level 대신)')
    ap.add_argument('--bias', type=float, default=None, help='yaw rate 고정 편향 크기 [rad/s]')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--src', default='/vesc/sensors/imu/raw')
    ap.add_argument('--dst', default='/noisy/imu')
    a, _ = ap.parse_known_args()
    sw, bias = LEVELS[a.level]
    rclpy.init()
    rclpy.spin(ImuNoise(a.sw if a.sw is not None else sw, a.bias if a.bias is not None else bias, a.seed, a.src, a.dst))


if __name__ == '__main__':
    main()
