#!/usr/bin/env python3
"""Record localization error of the driving pose against the simulator ground truth.

Evaluation tool only: ground truth is read here to score the estimate offline and
is never fed back to the car. The pose the car drives on (/car_state/pose by
default) is matched to /car_state/pose_GT by header stamp.

Usage: python3 pose_error_recorder.py --out run.csv [--est /car_state/pose] [--duration 120]
"""
import argparse
import bisect
import csv
import math
import time

import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node


def yaw_of(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def stamp_of(msg):
    return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9


class Recorder(Node):
    def __init__(self, est_topic, gt_topic, odom_topic):
        super().__init__('pose_error_recorder')
        self.gt_t, self.gt = [], []
        self.speed = 0.0
        self.rows = []
        self.create_subscription(PoseStamped, gt_topic, self.on_gt, 50)
        self.create_subscription(PoseStamped, est_topic, self.on_est, 50)
        self.create_subscription(Odometry, odom_topic, self.on_odom, 50)

    def on_odom(self, msg):
        self.speed = math.hypot(msg.twist.twist.linear.x, msg.twist.twist.linear.y)

    def on_gt(self, msg):
        p = msg.pose
        self.gt_t.append(stamp_of(msg))
        self.gt.append((p.position.x, p.position.y, yaw_of(p.orientation)))
        if len(self.gt_t) > 5000:
            del self.gt_t[:1000], self.gt[:1000]

    def gt_at(self, t):
        """Ground truth linearly interpolated to time t (None if out of range)."""
        i = bisect.bisect_left(self.gt_t, t)
        if i == 0 or i >= len(self.gt_t):
            return None
        t0, t1 = self.gt_t[i - 1], self.gt_t[i]
        if t1 - t0 > 0.1:
            return None
        a = (t - t0) / (t1 - t0) if t1 > t0 else 0.0
        (x0, y0, h0), (x1, y1, h1) = self.gt[i - 1], self.gt[i]
        dh = math.atan2(math.sin(h1 - h0), math.cos(h1 - h0))
        return x0 + a * (x1 - x0), y0 + a * (y1 - y0), h0 + a * dh

    def on_est(self, msg):
        t = stamp_of(msg)
        g = self.gt_at(t)
        if g is None:
            return
        p = msg.pose
        x, y, h = p.position.x, p.position.y, yaw_of(p.orientation)
        gx, gy, gh = g
        # Error split into along-track / cross-track using the true heading.
        dx, dy = x - gx, y - gy
        lon = dx * math.cos(gh) + dy * math.sin(gh)
        lat = -dx * math.sin(gh) + dy * math.cos(gh)
        dyaw = math.atan2(math.sin(h - gh), math.cos(h - gh))
        # Age of the estimate when it reaches a consumer (stamps are wall-clock in this sim).
        age = time.time() - t
        self.rows.append((t, gx, gy, x, y, math.hypot(dx, dy), lon, lat, dyaw, self.speed, age))


def summarize(rows):
    if not rows:
        return 'no matched samples'
    pos = sorted(r[5] for r in rows)
    yaw = sorted(abs(r[8]) for r in rows)
    q = lambda v, p: v[min(len(v) - 1, int(len(v) * p))]
    rmse = math.sqrt(sum(r[5] ** 2 for r in rows) / len(rows))
    age = sorted(r[10] for r in rows)
    return (f'n={len(rows)} pos_rmse={rmse:.3f}m p50={q(pos, .5):.3f} p95={q(pos, .95):.3f} '
            f'max={pos[-1]:.3f} | yaw p50={math.degrees(q(yaw, .5)):.2f}deg '
            f'p95={math.degrees(q(yaw, .95)):.2f}deg max={math.degrees(yaw[-1]):.2f}deg | '
            f'age p50={1e3 * q(age, .5):.0f}ms p95={1e3 * q(age, .95):.0f}ms')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--est', default='/car_state/pose')
    ap.add_argument('--gt', default='/car_state/pose_GT')
    ap.add_argument('--odom', default='/car_state/odom')
    ap.add_argument('--duration', type=float, default=0.0, help='seconds; 0 = until Ctrl+C')
    a = ap.parse_args()
    rclpy.init()
    node = Recorder(a.est, a.gt, a.odom)
    t0 = time.time()
    try:
        while rclpy.ok() and (a.duration <= 0 or time.time() - t0 < a.duration):
            rclpy.spin_once(node, timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    with open(a.out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['t', 'gt_x', 'gt_y', 'est_x', 'est_y', 'pos_err', 'lon_err', 'lat_err', 'yaw_err', 'speed', 'age'])
        w.writerows(node.rows)
    print(summarize(node.rows))


if __name__ == '__main__':
    main()
