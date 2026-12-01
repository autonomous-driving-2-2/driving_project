#!/usr/bin/env python3
"""Record localization error of the driving pose against the simulator ground truth.

Evaluation tool only: ground truth is read here to score the estimate offline and
is never fed back to the car. The pose the car drives on (/car_state/pose by
default) is matched to /car_state/pose_GT by header stamp.

It also scores the pose the way the C++ MPPI controller uses it: scan points are
projected to the map (closest beam per block of 8, range < 8 m, laser 0.27 m ahead)
and a point farther than 0.10 m from any wall becomes an obstacle candidate. With
no obstacles on track every such point is a phantom obstacle. The fraction is
reported for the estimate at the scan time, for the newest estimate available
when the scan arrives (what a consumer without prediction sees), and for ground
truth (the floor set by the map and the sensor itself).

Usage: python3 pose_error_recorder.py --out run.csv [--est /car_state/pose] [--duration 120]
       [--map <race_stack>/stack_master/maps/berlin/berlin.yaml]
"""
import argparse
import bisect
import csv
import math
import os
import time

import numpy as np
import rclpy
import yaml
from PIL import Image
from rclpy.qos import qos_profile_sensor_data
from scipy.ndimage import distance_transform_edt
from sensor_msgs.msg import LaserScan
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node


def yaw_of(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def stamp_of(msg):
    return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9


class Recorder(Node):
    def __init__(self, est_topic, gt_topic, odom_topic, map_yaml, scan_every):
        super().__init__('pose_error_recorder')
        self.gt_t, self.gt = [], []
        self.est_t, self.est = [], []
        self.scans = []          # (stamp, ranges, newest estimate at arrival)
        self.scan_every = scan_every
        self.n_scan = 0
        self.dist = None
        if map_yaml:
            self.load_map(map_yaml)
            self.create_subscription(LaserScan, '/scan', self.on_scan, qos_profile_sensor_data)
        self.speed = 0.0
        self.rows = []
        self.create_subscription(PoseStamped, gt_topic, self.on_gt, 50)
        self.create_subscription(PoseStamped, est_topic, self.on_est, 50)
        self.create_subscription(Odometry, odom_topic, self.on_odom, 50)

    def load_map(self, map_yaml):
        """Distance (m) from each free cell to the nearest wall, as the controller builds it."""
        with open(map_yaml) as f:
            meta = yaml.safe_load(f)
        img = np.asarray(Image.open(os.path.join(os.path.dirname(map_yaml), meta['image'])).convert('L'),
                         dtype=np.float64) / 255.0
        occ = img if meta.get('negate', 0) else 1.0 - img
        free = occ < meta.get('free_thresh', 0.196)
        free[0, :] = free[-1, :] = free[:, 0] = free[:, -1] = False
        self.dist = distance_transform_edt(free[::-1]) * meta['resolution']   # row 0 = lowest y
        self.res = meta['resolution']
        self.origin = meta['origin']

    def on_scan(self, msg):
        self.n_scan += 1
        if self.n_scan % self.scan_every:
            return
        newest = (self.est_t[-1], self.est[-1]) if self.est_t else None
        self.scans.append((stamp_of(msg), np.asarray(msg.ranges, dtype=np.float32),
                           msg.angle_min, msg.angle_increment, newest))

    def phantom_fraction(self, pose, ranges, a0, da):
        """Fraction of projected scan blocks the controller would keep as obstacles."""
        x, y, h = pose
        n = len(ranges) // 8 * 8
        blk = ranges[:n].reshape(-1, 8).copy()
        blk[~np.isfinite(blk)] = np.inf
        j = np.argmin(blk, axis=1)
        r = blk[np.arange(len(blk)), j]
        ok = r < 8.0
        idx = np.arange(len(blk)) * 8 + j
        ang = h + a0 + idx * da
        px = x + 0.27 * math.cos(h) + r * np.cos(ang)
        py = y + 0.27 * math.sin(h) + r * np.sin(ang)
        cx = np.floor((px - self.origin[0]) / self.res).astype(int)
        cy = np.floor((py - self.origin[1]) / self.res).astype(int)
        inside = (cx >= 0) & (cy >= 0) & (cx < self.dist.shape[1]) & (cy < self.dist.shape[0])
        d = np.zeros(len(r))
        d[inside] = self.dist[cy[inside], cx[inside]]
        d[~inside] = np.inf
        keep = ok & (d >= 0.10)
        return keep.sum() / max(ok.sum(), 1)

    def phantom_report(self):
        if self.dist is None or not self.scans:
            return 'phantom: no scans'
        out = {'gt': [], 'est_at_scan': [], 'est_newest': []}
        for t, ranges, a0, da, newest in self.scans:
            g = self.gt_at(t)
            e = interp(self.est_t, self.est, t)
            if g is None or e is None:
                continue
            out['gt'].append(self.phantom_fraction(g, ranges, a0, da))
            out['est_at_scan'].append(self.phantom_fraction(e, ranges, a0, da))
            if newest is not None:
                out['est_newest'].append(self.phantom_fraction(newest[1], ranges, a0, da))
        return 'phantom obstacle fraction ' + ' '.join(
            f'{k}={100 * np.mean(v):.2f}%' for k, v in out.items() if v) + f' (scans={len(out["gt"])})'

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
        return interp(self.gt_t, self.gt, t)

    def on_est(self, msg):
        t = stamp_of(msg)
        g = self.gt_at(t)
        if g is None:
            return
        p = msg.pose
        x, y, h = p.position.x, p.position.y, yaw_of(p.orientation)
        if not self.est_t or t > self.est_t[-1]:
            self.est_t.append(t)
            self.est.append((x, y, h))
        gx, gy, gh = g
        # Error split into along-track / cross-track using the true heading.
        dx, dy = x - gx, y - gy
        lon = dx * math.cos(gh) + dy * math.sin(gh)
        lat = -dx * math.sin(gh) + dy * math.cos(gh)
        dyaw = math.atan2(math.sin(h - gh), math.cos(h - gh))
        # Age of the estimate when it reaches a consumer (stamps are wall-clock in this sim).
        age = time.time() - t
        self.rows.append((t, gx, gy, x, y, math.hypot(dx, dy), lon, lat, dyaw, self.speed, age))


def interp(ts, vals, t, max_gap=0.1):
    """(x, y, yaw) linearly interpolated to time t from sorted stamps (None if not covered)."""
    i = bisect.bisect_left(ts, t)
    if i == 0 or i >= len(ts):
        return None
    t0, t1 = ts[i - 1], ts[i]
    if t1 - t0 > max_gap:
        return None
    a = (t - t0) / (t1 - t0) if t1 > t0 else 0.0
    (x0, y0, h0), (x1, y1, h1) = vals[i - 1], vals[i]
    dh = math.atan2(math.sin(h1 - h0), math.cos(h1 - h0))
    return x0 + a * (x1 - x0), y0 + a * (y1 - y0), h0 + a * dh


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
    ap.add_argument('--map', default=os.path.expanduser(
        '~/forza_ws/race_stack/stack_master/maps/berlin/berlin.yaml'), help="map yaml; '' disables")
    ap.add_argument('--scan-every', type=int, default=4, help='score every n-th scan')
    a = ap.parse_args()
    rclpy.init()
    node = Recorder(a.est, a.gt, a.odom, a.map, a.scan_every)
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
    print(node.phantom_report())


if __name__ == '__main__':
    main()
