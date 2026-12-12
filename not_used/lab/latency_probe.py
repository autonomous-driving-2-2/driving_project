#!/usr/bin/env python3
"""Topic rates and the sensor-to-command latency of the running stack (measurement only).

Listens to the pipeline topics and prints, every --period seconds and at the end:

  rate     : messages per second and the largest gap between two messages (jitter)
  transport: arrival time - header stamp, for stamped topics (how old a message is when it arrives)
  chain    : the stages of one control cycle, each measured at the moment the next one fires
     scan -> pose   : /car_state/pose arrival - stamp of the newest /scan at that moment
     pose -> path   : /local_waypoints arrival - arrival of the newest /car_state/pose
     path -> drive  : /drive arrival - arrival of the newest /local_waypoints
     scan -> drive  : /drive arrival - stamp of the newest /scan  (age of the LiDAR data behind a command)
     path(scan) -> drive : /drive arrival - stamp of the scan the newest path was planned on
                           (end-to-end: LiDAR sample -> planner -> controller -> command)

All times are wall clock (the simulator bridge publishes no /clock, so stamps are wall clock too).
Reads no ground-truth topic and publishes nothing.

  python3 latency_probe.py --duration 60 --out latency.json
"""
import argparse
import json
import statistics
import time

import rclpy
from ackermann_msgs.msg import AckermannDriveStamped
from f110_msgs.msg import WpntArray
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu, LaserScan

TOPICS = [('/scan', LaserScan, True), ('/vesc/sensors/imu/raw', Imu, True),
          ('/car_state/pose', PoseStamped, True), ('/car_state/odom', Odometry, True),
          ('/local_waypoints', WpntArray, False), ('/drive', AckermannDriveStamped, False)]


def stamp_s(msg):
    s = msg.header.stamp
    return s.sec + s.nanosec * 1e-9


def summary(xs, scale=1e3):
    if not xs:
        return None
    xs = sorted(xs)
    q = lambda p: xs[min(len(xs) - 1, int(p * len(xs)))] * scale
    return {'n': len(xs), 'mean': round(statistics.fmean(xs) * scale, 2), 'p50': round(q(0.5), 2),
            'p95': round(q(0.95), 2), 'max': round(xs[-1] * scale, 2)}


class Probe(Node):
    def __init__(self, a):
        super().__init__('latency_probe')
        self.a = a
        self.arr = {t: [] for t, _, _ in TOPICS}       # arrival times
        self.transport = {t: [] for t, _, st in TOPICS if st}
        self.chain = {k: [] for k in ('scan->pose', 'pose->path', 'path->drive', 'scan->drive',
                                      'path(scan)->drive')}
        self.last = {}                                  # topic -> (arrival, stamp)
        self.path_scan_stamp = None                     # scan stamp behind the newest path
        for t, typ, stamped in TOPICS:
            qos = qos_profile_sensor_data if t in ('/scan', '/vesc/sensors/imu/raw') else 10
            self.create_subscription(typ, t, lambda m, t=t, st=stamped: self.on(t, m, st), qos)
        self.t0 = time.time()
        self.create_timer(a.period, self.print_report)

    def on(self, topic, msg, stamped):
        now = time.time()
        if now - self.t0 < self.a.warmup:
            return
        self.arr[topic].append(now)
        st = stamp_s(msg) if stamped else None
        if stamped:
            self.transport[topic].append(now - st)
        L = self.last
        if topic == '/car_state/pose' and '/scan' in L:
            self.chain['scan->pose'].append(now - L['/scan'][1])
        elif topic == '/local_waypoints':
            if '/car_state/pose' in L:
                self.chain['pose->path'].append(now - L['/car_state/pose'][0])
            self.path_scan_stamp = L['/scan'][1] if '/scan' in L else None
        elif topic == '/drive':
            if '/local_waypoints' in L:
                self.chain['path->drive'].append(now - L['/local_waypoints'][0])
            if '/scan' in L:
                self.chain['scan->drive'].append(now - L['/scan'][1])
            if self.path_scan_stamp is not None:
                self.chain['path(scan)->drive'].append(now - self.path_scan_stamp)
        L[topic] = (now, st)

    def report(self):
        rates = {}
        for t, ts in self.arr.items():
            if len(ts) > 1:
                span = ts[-1] - ts[0]
                gaps = [b - a for a, b in zip(ts, ts[1:])]
                rates[t] = {'hz': round((len(ts) - 1) / span, 1) if span > 0 else None,
                            'max_gap_ms': round(max(gaps) * 1e3, 1)}
            else:
                rates[t] = None
        return {'rate': rates,
                'transport_ms': {t: summary(v) for t, v in self.transport.items()},
                'chain_ms': {k: summary(v) for k, v in self.chain.items()}}

    def print_report(self):
        r = self.report()
        lines = [f'--- {time.time() - self.t0:.0f} s']
        for t, v in r['rate'].items():
            tr = r['transport_ms'].get(t)
            lines.append(f'{t:24s} ' + (f"{v['hz']:6.1f} Hz  max gap {v['max_gap_ms']:6.1f} ms" if v else '   (no messages)')
                         + (f"   transport p50 {tr['p50']:.1f} p95 {tr['p95']:.1f} ms" if tr else ''))
        for k, v in r['chain_ms'].items():
            if v:
                lines.append(f'{k:24s} mean {v["mean"]:6.1f}  p50 {v["p50"]:6.1f}  p95 {v["p95"]:6.1f}  max {v["max"]:6.1f} ms')
        self.get_logger().info('\n'.join(lines))
        if self.a.out:
            with open(self.a.out, 'w') as f:
                json.dump(r, f, indent=1)
        if self.a.duration and time.time() - self.t0 >= self.a.duration:
            raise SystemExit


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--duration', type=float, default=0, help='stop after this many seconds (0 = Ctrl+C)')
    ap.add_argument('--period', type=float, default=10.0, help='print every this many seconds')
    ap.add_argument('--warmup', type=float, default=3.0, help='ignore the first seconds')
    ap.add_argument('--out', default='latency.json')
    a = ap.parse_args()
    rclpy.init()
    node = Probe(a)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit, ExternalShutdownException):
        pass
    node.print_report()
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
