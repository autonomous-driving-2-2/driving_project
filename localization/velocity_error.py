#!/usr/bin/env python3
"""
Score the EKF velocity against the simulator velocity (test tool, offline replay only).

Records /early_fusion/odom (EKF) and /car_state/odom_GT (simulator, from the bag) for the given
wall-clock duration, then writes forward/lateral speed error and the time lag at which the EKF
speed best matches the simulator. Ground truth is only read here for scoring.

Usage: velocity_error.py --out velocity.txt --duration 160
"""
# 이 스크립트는 양진우 담당 (측위 시험 도구, 실주행에는 쓰지 않음)
import argparse
import time

import numpy as np
import rclpy
from nav_msgs.msg import Odometry


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--duration', type=float, required=True)
    ap.add_argument('--min-speed', type=float, default=0.5)
    a, ros_args = ap.parse_known_args()
    rclpy.init(args=ros_args)
    n = rclpy.create_node('velocity_error')
    ek, gt = [], []
    st = lambda m: m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
    n.create_subscription(Odometry, '/early_fusion/odom',
                          lambda m: ek.append((st(m), m.twist.twist.linear.x, m.twist.twist.linear.y)), 100)
    n.create_subscription(Odometry, '/car_state/odom_GT',
                          lambda m: gt.append((st(m), m.twist.twist.linear.x, m.twist.twist.linear.y)), 100)
    t0 = time.time()
    while time.time() - t0 < a.duration and rclpy.ok():
        rclpy.spin_once(n, timeout_sec=0.1)
    if len(ek) < 50 or len(gt) < 50:
        open(a.out, 'w').write('not enough data\n')
        return
    ek = np.array(sorted(ek)); gt = np.array(sorted(gt))
    t = np.arange(max(ek[0, 0], gt[0, 0]) + 1.0, min(ek[-1, 0], gt[-1, 0]) - 1.0, 0.005)
    gx = np.interp(t, gt[:, 0], gt[:, 1]); gy = np.interp(t, gt[:, 0], gt[:, 2])
    ex = np.interp(t, ek[:, 0], ek[:, 1]); ey = np.interp(t, ek[:, 0], ek[:, 2])
    m = np.abs(gx) > a.min_speed
    dx, dy = ex[m] - gx[m], ey[m] - gy[m]
    best = min((np.mean((np.interp(t + lag, ek[:, 0], ek[:, 1]) - gx)[m] ** 2), lag)
               for lag in np.arange(-0.15, 0.1501, 0.002))
    lines = [
        f'vx rmse {np.sqrt(np.mean(dx**2)):.3f} m/s, p95 |err| {np.percentile(np.abs(dx), 95):.3f}, '
        f'mean {np.mean(dx):+.3f}',
        f'vy rmse {np.sqrt(np.mean(dy**2)):.3f} m/s, p95 |err| {np.percentile(np.abs(dy), 95):.3f}',
        f'lag {1000*best[1]:+.0f} ms (EKF speed matches the simulator when shifted by this; + = EKF late), '
        f'rmse at best lag {np.sqrt(best[0]):.3f} m/s',
        f'samples {int(m.sum())} (speed > {a.min_speed} m/s)',
    ]
    open(a.out, 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
