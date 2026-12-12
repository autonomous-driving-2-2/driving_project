#!/usr/bin/env python3
"""TEST TOOL: add unmapped obstacles to a replayed scan.

The race puts 1/3/5 random 0.3 m obstacles on the track that the map does not contain,
and they can pull a scan-matching localizer off. Recording a drive with real obstacles
needs a driver that avoids them; instead, replay a clean bag with /scan remapped to
/scan_raw and let this node ray-cast circular obstacles (radius 0.15 m) into it.
Rays are cast from the laser pose of the recorded ground truth: this only synthesizes
sensor data for the test, the localizer under test never sees ground truth.

Obstacles sit beside the raceline (0.35-0.8 m off, either side; the recorded car drives
the raceline and would otherwise pass through them) at random arc positions, re-drawn
every lap of driven distance like the race manager does.

Usage: scan_obstacle_relay.py --num 5 --seed 0
"""
import argparse
import bisect
import math

import numpy as np
import rclpy
from f110_msgs.msg import WpntArray
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan

RADIUS = 0.15
LASER_X = 0.27


def yaw_of(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class ScanObstacleRelay(Node):
    def __init__(self, num, seed, min_offset, max_offset):
        super().__init__('scan_obstacle_relay')
        self.num, self.min_offset, self.max_offset = num, min_offset, max_offset
        self.rng = np.random.default_rng(seed)
        self.line = None
        self.obs = np.zeros((0, 2))
        self.gt_t, self.gt = [], []
        self.travel, self.last_xy, self.next_redraw = 0.0, None, 0.0
        # Reliable: compatible with both reliable (particle filter) and best-effort subscribers.
        self.pub = self.create_publisher(LaserScan, '/scan', 10)
        self.create_subscription(LaserScan, '/scan_raw', self.on_scan, qos_profile_sensor_data)
        self.create_subscription(PoseStamped, '/car_state/pose_GT', self.on_gt, 50)
        self.create_subscription(WpntArray, '/global_waypoints', self.on_line, 1)

    def on_line(self, m):
        if self.line is None and len(m.wpnts) > 10:
            self.line = np.array([(w.x_m, w.y_m, w.psi_rad, w.s_m) for w in m.wpnts])
            self.lap = self.line[-1, 3]

    def on_gt(self, m):
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        p = m.pose.position
        self.gt_t.append(t)
        self.gt.append((p.x, p.y, yaw_of(m.pose.orientation)))
        if len(self.gt_t) > 3000:
            del self.gt_t[:1000], self.gt[:1000]
        if self.last_xy is not None:
            self.travel += math.hypot(p.x - self.last_xy[0], p.y - self.last_xy[1])
        self.last_xy = (p.x, p.y)

    def redraw(self, car_xy):
        """Place obstacles on the raceline, none within 3 m of the car."""
        obs = []
        while len(obs) < self.num:
            i = self.rng.integers(len(self.line))
            x, y, psi, _ = self.line[i]
            off = self.rng.choice([-1.0, 1.0]) * self.rng.uniform(self.min_offset, self.max_offset)
            ox, oy = x - off * math.sin(psi), y + off * math.cos(psi)
            if math.hypot(ox - car_xy[0], oy - car_xy[1]) > 3.0:
                obs.append((ox, oy))
        self.obs = np.array(obs)

    def pose_at(self, t):
        i = bisect.bisect_left(self.gt_t, t)
        if not self.gt_t:
            return None
        i = min(max(i, 0), len(self.gt_t) - 1)
        return self.gt[i]

    def on_scan(self, m):
        pose = self.pose_at(m.header.stamp.sec + m.header.stamp.nanosec * 1e-9)
        if self.line is not None and pose is not None and self.num > 0:
            if self.travel >= self.next_redraw:
                self.redraw(pose[:2])
                self.next_redraw = self.travel + self.lap
            x, y, h = pose
            px, py = x + LASER_X * math.cos(h), y + LASER_X * math.sin(h)
            ranges = np.asarray(m.ranges, dtype=np.float64)
            ang = h + m.angle_min + np.arange(len(ranges)) * m.angle_increment
            ux, uy = np.cos(ang), np.sin(ang)
            for ox, oy in self.obs:
                cx, cy = ox - px, oy - py
                tproj = ux * cx + uy * cy
                d2 = cx * cx + cy * cy - tproj * tproj
                hit = (tproj > 0) & (d2 < RADIUS * RADIUS)
                r = tproj - np.sqrt(np.maximum(RADIUS * RADIUS - d2, 0.0))
                upd = hit & (r < ranges) & (r > m.range_min)
                ranges[upd] = r[upd]
            m.ranges = ranges.astype(np.float32).tolist()
        self.pub.publish(m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--num', type=int, default=5)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--min-offset', type=float, default=0.35, help='min lateral offset from the raceline [m]')
    ap.add_argument('--max-offset', type=float, default=0.8, help='max lateral offset from the raceline [m]')
    a = ap.parse_args()
    rclpy.init()
    rclpy.spin(ScanObstacleRelay(a.num, a.seed, a.min_offset, a.max_offset))


if __name__ == '__main__':
    main()
