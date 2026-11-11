#!/usr/bin/env python3
"""Drives one evaluation run: counts laps on ground truth, recovers the car after a
collision or a 5 s standstill, and writes a result JSON.

A lap is a failure if anything happened during it (collision of either kind, or a stuck
recovery). Lap time is only meaningful for clean laps.
"""

import argparse
import json
import math
import os
import sys
import time
from collections import defaultdict

import numpy as np
import rclpy
from geometry_msgs.msg import PoseArray, PoseWithCovarianceStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Int32, String

sys.path.insert(0, '/home/misys/forza_ws/race_stack/utilities/nodes/race_manager')
from race_manager.track import Track, crossed_forward  # noqa: E402

RATE_TOPICS = {
    'scan': ('/scan', 'sensor_msgs/msg/LaserScan'),
    'obstacles': ('/perception/obstacles', 'f110_msgs/msg/ObstacleArray'),
    'otwpnts': ('/planner/avoidance/otwpnts', 'f110_msgs/msg/OTWpntArray'),
    'drive': ('/drive', 'ackermann_msgs/msg/AckermannDriveStamped'),
    'pf_pose': ('/pf/viz/inferred_pose', 'geometry_msgs/msg/PoseStamped'),
}


class Supervisor(Node):
    def __init__(self, a):
        super().__init__('tuning_supervisor')
        self.a = a
        self.track = Track(a.wpnts)
        self.line_a, self.line_b, self.heading = self.track.finish_line()
        self.L = self.track.length

        self.t_start = time.monotonic()
        self.pos = None
        self.prev_pos = None
        self.yaw = 0.0
        self.speed = 0.0
        self.prev_s = None

        self.timing = False
        self.lap_t0 = None
        self.lap_progress = 0.0
        self.laps = []
        self.cur_events = []
        self.obstacles = []

        self.prev_kind = 'none'
        self.slow_since = None
        self.cooldown_until = 0.0
        self.pending_recover = None  # (due_time, reason)
        self.state = 'unknown'
        self.state_time = defaultdict(float)
        self.state_t = time.monotonic()
        self.lat_err = []
        self.done = False
        self.moved = False
        self.total_prog = 0.0
        self.prog_mark = (time.monotonic(), 0.0)
        self.status = 'running'

        self.counts = defaultdict(int)
        self.create_subscription(Odometry, '/car_state/odom_GT', self.odom_cb, 20)
        self.create_subscription(String, '/sim/collision', self.coll_cb, 10)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(PoseArray, '/sim/obstacles', self.obs_cb, latched)
        self.create_subscription(String, '/state', self.state_cb, 10)
        self._rate_subs(a.controller)
        self.reset_pub = self.create_publisher(PoseWithCovarianceStamped, '/initialpose', 10)
        # the supervisor owns the lap boundary, so lap k always gets layout k
        self.lap_pub = self.create_publisher(Int32, '/sim/lap_count', 10)
        self.create_timer(0.05, self.tick)
        self.create_timer(1.0, self.write)

    # ---------------- inputs ----------------
    def _rate_subs(self, controller):
        from importlib import import_module
        for name, (topic, typ) in RATE_TOPICS.items():
            if controller == 'TLN' and name in ('obstacles', 'otwpnts', 'pf_pose'):
                continue
            pkg, _, cls = typ.split('/')
            msg_t = getattr(import_module(f'{pkg}.msg'), cls)
            self.create_subscription(msg_t, topic, self._counter(name),
                                     QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT))

    def _counter(self, name):
        def cb(_):
            self.counts[name] += 1
        return cb

    def state_cb(self, msg):
        now = time.monotonic()
        self.state_time[self.state] += now - self.state_t
        self.state_t = now
        self.state = msg.data.replace('StateType.', '')

    def obs_cb(self, msg):
        self.obstacles = [(p.position.x, p.position.y) for p in msg.poses]

    def odom_cb(self, msg):
        self.counts['odom'] += 1
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        self.yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        self.speed = math.hypot(msg.twist.twist.linear.x, msg.twist.twist.linear.y)
        if self.speed > 0.3:
            self.moved = True
        self.pos = (p.x, p.y)
        if self.prev_pos is None:
            self.prev_pos = self.pos
            return
        s_now = self.track.nearest_s(*self.pos)
        if self.prev_s is not None:
            d = self.track.arc_delta(self.prev_s, s_now)
            self.total_prog += d
            if self.timing:
                self.lap_progress += d
        if crossed_forward(self.prev_pos, self.pos, self.line_a, self.line_b, self.heading):
            self.on_line()
        self.prev_s = s_now
        self.prev_pos = self.pos
        if self.timing:
            i = int(np.argmin((self.track.x - p.x) ** 2 + (self.track.y - p.y) ** 2))
            self.lat_err.append(math.hypot(self.track.x[i] - p.x, self.track.y[i] - p.y))

    def on_line(self):
        now = time.monotonic()
        if not self.timing:
            self.timing = True
            self.lap_t0 = now
            self.lap_progress = 0.0
            self.cur_events = []
            self.get_logger().info('timing started')
            return
        if self.lap_progress < self.L / 2:
            return
        self.laps.append({
            'lap': len(self.laps) + 1,
            'time': round(now - self.lap_t0, 3),
            'events': self.cur_events,
            'clean': not self.cur_events,
        })
        self.get_logger().info(f'lap {len(self.laps)} {now - self.lap_t0:.2f}s events={len(self.cur_events)}')
        self.lap_pub.publish(Int32(data=len(self.laps)))
        self.lap_t0 = now
        self.lap_progress = 0.0
        self.cur_events = []
        if len(self.laps) >= self.a.laps:
            self.status = 'finished'
            self.done = True

    def coll_cb(self, msg):
        kind = msg.data
        rising = kind in ('obstacle', 'wall') and self.prev_kind == 'none'
        self.prev_kind = kind
        if not rising or self.pos is None or time.monotonic() < self.cooldown_until:
            return
        self.event(kind)
        self.pending_recover = (time.monotonic() + 0.3, kind)

    def event(self, kind):
        ev = {'kind': kind, 't': round(time.monotonic() - self.t_start, 2),
              'x': round(self.pos[0], 2), 'y': round(self.pos[1], 2),
              's': round(self.track.nearest_s(*self.pos), 2), 'state': self.state}
        if self.timing:
            self.cur_events.append(ev)
        self.get_logger().warn(f'event {ev}')

    # ---------------- recovery ----------------
    def recovery_pose(self, reason='collision'):
        i0 = int(np.argmin((self.track.x - self.pos[0]) ** 2 + (self.track.y - self.pos[1]) ** 2))
        n = len(self.track.s)
        ds = self.L / (n - 1)
        obs = np.array(self.obstacles) if self.obstacles else np.zeros((0, 2))
        if reason == 'stuck' and len(obs):
            # a standstill means something ahead holds the car: put it past every obstacle
            # within 4 m ahead (chained, so a cluster is cleared as a whole)
            s0 = self.track.s[i0]
            ahead = sorted(a for a in (self.track.arc_delta(s0, self.track.nearest_s(ox, oy))
                                       for ox, oy in obs) if 0 < a <= 4.0)
            reach = ahead[0] if ahead else 0.0
            for a in ahead[1:]:
                if a <= reach + 1.0:
                    reach = a
            if reach > 0:
                i0 = (i0 + int((reach + 0.3) / ds)) % (n - 1)

        def clear(j, r):
            if not len(obs):
                return True
            return np.min(np.hypot(obs[:, 0] - self.track.x[j], obs[:, 1] - self.track.y[j])) >= r

        for step in range(int(0.3 / ds), int(5.0 / ds)):
            j = (i0 + step) % (n - 1)
            ahead_ok = all(clear((j + k) % (n - 1), 0.5) for k in range(0, int(0.8 / ds), 2))
            if clear(j, 0.6) and ahead_ok:
                return j
        return (i0 + int(1.0 / ds)) % (n - 1)

    def recover(self, reason):
        j = self.recovery_pose(reason)
        m = PoseWithCovarianceStamped()
        m.header.frame_id = 'map'
        m.header.stamp = self.get_clock().now().to_msg()
        m.pose.pose.position.x = float(self.track.x[j])
        m.pose.pose.position.y = float(self.track.y[j])
        yaw = float(self.track.psi[j])
        m.pose.pose.orientation.z = math.sin(yaw / 2)
        m.pose.pose.orientation.w = math.cos(yaw / 2)
        self.reset_pub.publish(m)
        self.cooldown_until = time.monotonic() + 1.0
        self.prog_mark = (self.cooldown_until, self.total_prog)
        self.slow_since = None
        self.prev_kind = 'none'
        self.get_logger().warn(f'recovered ({reason}) to s={self.track.s[j]:.2f}')

    # ---------------- main loop ----------------
    def tick(self):
        now = time.monotonic()
        if self.pending_recover and now >= self.pending_recover[0]:
            reason = self.pending_recover[1]
            self.pending_recover = None
            self.recover(reason)
            return
        if self.pos is None:
            if now - self.t_start > self.a.start_timeout:
                self.status, self.done = 'no_odom', True
            return
        if not self.timing and now - self.t_start > self.a.start_timeout:
            self.status, self.done = 'start_timeout', True
            return
        if self.moved and now > self.cooldown_until and self.pending_recover is None:
            if self.speed < self.a.stuck_speed:
                if self.slow_since is None:
                    self.slow_since = now
                elif now - self.slow_since >= self.a.stuck_sec:
                    self.event('stuck')
                    self.recover('stuck')
            else:
                self.slow_since = None
        # moving but not getting anywhere (reversed, circling): no 2 m of forward arc in 15 s
        if self.moved and now > self.cooldown_until and self.pending_recover is None:
            t_mark, p_mark = self.prog_mark
            if self.total_prog - p_mark >= 2.0:
                self.prog_mark = (now, self.total_prog)
            elif now - t_mark >= 15.0:
                self.event('no_progress')
                self.recover('stuck')
                self.prog_mark = (now, self.total_prog)
        if now - self.t_start > self.a.max_time:
            self.status, self.done = 'max_time', True

    def summary(self):
        el = max(time.monotonic() - self.t_start, 1e-6)
        clean = [l['time'] for l in self.laps if l['clean']]
        ev = [e for l in self.laps for e in l['events']]
        st = dict(self.state_time)
        st[self.state] = st.get(self.state, 0) + time.monotonic() - self.state_t
        return {
            'status': self.status,
            'laps_done': len(self.laps),
            'success_laps': len(clean),
            'success_rate': round(len(clean) / self.a.laps, 3),
            'mean_clean_lap': round(float(np.mean(clean)), 3) if clean else None,
            'best_clean_lap': round(min(clean), 3) if clean else None,
            'mean_lap_all': round(float(np.mean([l['time'] for l in self.laps])), 3) if self.laps else None,
            'n_obstacle': sum(e['kind'] == 'obstacle' for e in ev),
            'n_wall': sum(e['kind'] == 'wall' for e in ev),
            'n_stuck': sum(e['kind'] == 'stuck' for e in ev),
            'n_no_progress': sum(e['kind'] == 'no_progress' for e in ev),
            'mean_lat_err': round(float(np.mean(self.lat_err)), 3) if self.lat_err else None,
            'rates_hz': {k: round(v / el, 1) for k, v in self.counts.items()},
            'state_time_s': {k: round(v, 1) for k, v in st.items()},
            'wall_time_s': round(el, 1),
            'laps': self.laps,
            'pending_events': self.cur_events,
        }

    def write(self):
        tmp = self.a.out + '.tmp'
        with open(tmp, 'w') as f:
            json.dump(self.summary(), f, indent=1)
        os.replace(tmp, self.a.out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True)
    p.add_argument('--wpnts', required=True)
    p.add_argument('--controller', default='MAP')
    p.add_argument('--laps', type=int, default=10)
    p.add_argument('--stuck_sec', type=float, default=5.0)
    p.add_argument('--stuck_speed', type=float, default=0.1)
    p.add_argument('--start_timeout', type=float, default=90.0)
    p.add_argument('--max_time', type=float, default=1200.0)
    a = p.parse_args()
    rclpy.init()
    n = Supervisor(a)
    try:
        while rclpy.ok() and not n.done:
            rclpy.spin_once(n, timeout_sec=0.1)
    except KeyboardInterrupt:
        n.status = 'interrupted'
    n.write()
    n.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
