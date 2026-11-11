#!/usr/bin/env python3
"""race_stack ROS2 시뮬레이션(또는 실차)에서 MPPI planner + Pure Pursuit 로 주행하는 노드.

TLN(tln_inference)처럼 controller 자리를 대신한다: race_stack의 controller(head_to_head)는 띄우지 않는다.

    받는 토픽: /scan (LaserScan), /car_state/pose (PoseStamped, PF/EKF), /car_state/odom (Odometry)
    내는 토픽: /drive (AckermannDriveStamped), /mppi_planner/markers (MarkerArray, 시각화)

20 Hz(학습 제어 주기 0.05 s)로 최신 스캔·위치·속도를 받아:
  관측 (environment.World.observe 와 동일) → 정책 + MPPI 경로 → PP → /drive

Gym 평가와 다른 점: 위치·헤딩 = PF 추정값, 속도 = odom (vx, vy, ω), 가속도 = odom 속도 차분 + ω×v.

    source /opt/ros/humble/setup.bash && source /home/misys/forza_ws/race_stack/install/setup.bash
    python3 ros_node.py --run runs/p60 --ckpt ckpt_003000.pt
"""

import argparse
import math
import signal
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

import rclpy
from ackermann_msgs.msg import AckermannDriveStamped
from geometry_msgs.msg import Point, PoseStamped
from nav_msgs.msg import Odometry
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from std_msgs.msg import ColorRGBA
from visualization_msgs.msg import Marker, MarkerArray

from evaluate import Planner, act
from mppi_sampling import polar_to_xy
from train import load_planner


def yaw_of(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def rgba(r, g, b, a=1.0):
    return ColorRGBA(r=float(r), g=float(g), b=float(b), a=float(a))


def speed_color(v, vmax=9.0):
    t = min(max(v / vmax, 0.0), 1.0)          # 파랑(느림) → 초록 → 노랑(빠름)
    return rgba(min(1.0, 2 * t), min(1.0, 0.4 + t), max(0.0, 1.0 - 2 * t))


class MppiPlannerNode:
    def __init__(self, node, a):
        self.node = node
        torch.set_num_threads(a.threads)
        (self.world, model, cost, log_lam, self.pp, ck, cfg) = load_planner(Path(a.run), a.ckpt, a.pp)
        self.planner = Planner(model, cost, log_lam, cfg["planner"]["K_eval"], sigma_min=cfg["planner"].get("sigma_min"),
                               noise=cfg["planner"].get("noise", "iid"))
        self.dt = self.world.dt
        self.n_samples = a.samples
        node.get_logger().info(f"planner {ck} (K {self.planner.K}, noise {self.planner.noise})")

        self.scan = None
        self.scan_frame = "laser"
        self.pose = None                      # (x, y, yaw) 차 기준점 (base_link)
        self.odom = None                      # (vx, vy, wz) 차 기준
        self.hist = deque([(0.0, 0.0)] * self.world.hist_len, maxlen=self.world.hist_len)
        self.prev_bv, self.prev_t = None, None
        self.lat_ms = deque(maxlen=200)

        node.create_subscription(LaserScan, a.scan_topic, self.on_scan, qos_profile_sensor_data)
        node.create_subscription(PoseStamped, a.pose_topic, self.on_pose, 10)
        node.create_subscription(Odometry, a.odom_topic, self.on_odom, 10)
        self.debug_ticks = a.debug
        self.gt = None
        if a.debug:
            node.create_subscription(PoseStamped, "/car_state/pose_GT", self.on_gt, 10)
        self.drive_pub = node.create_publisher(AckermannDriveStamped, a.drive_topic, 10)
        self.mk_pub = node.create_publisher(MarkerArray, "/mppi_planner/markers", 10)
        node.create_timer(self.dt, self.tick)
        self.n_tick = 0

    # ------------------------------------------------------------ callbacks
    def on_scan(self, m: LaserScan):
        self.scan = np.asarray(m.ranges, dtype=np.float64)
        self.scan_frame = m.header.frame_id or "laser"

    def on_pose(self, m: PoseStamped):
        p = m.pose
        self.pose = (p.position.x, p.position.y, yaw_of(p.orientation))

    def on_gt(self, m: PoseStamped):
        p = m.pose
        self.gt = (p.position.x, p.position.y, yaw_of(p.orientation))

    def on_odom(self, m: Odometry):
        t = m.twist.twist
        self.odom = (t.linear.x, t.linear.y, t.angular.z)

    # ----------------------------------------------------------------- tick
    def tick(self):
        if self.scan is None or self.pose is None or self.odom is None:
            return
        if self.scan.shape[0] != int(self.world.sim_cfg.sim.num_beams):
            self.node.get_logger().error(f"scan has {self.scan.shape[0]} beams, planner expects "
                                         f"{self.world.sim_cfg.sim.num_beams}", throttle_duration_sec=5.0)
            return
        t0 = time.perf_counter()
        x, y, yaw = self.pose
        vx, vy, wz = self.odom
        v = math.hypot(vx, vy)
        beta = math.atan2(vy, vx) if v > 0.05 else 0.0
        # Gym 상태 벡터 꼴 [x, y, δ, v, yaw, ω, β] (δ는 관측에 안 쓰임)
        state = np.array([x, y, 0.0, v, yaw, wz, beta])
        bv = np.array([vx, vy])
        now = time.perf_counter()
        if self.prev_bv is None:
            dv = np.zeros(2)
        else:
            dv = (bv - self.prev_bv) / max(now - self.prev_t, 1e-3)
        acc = np.array([dv[0] - wz * vy, dv[1] + wz * vx])
        self.prev_bv, self.prev_t = bv, now

        obs = self.world.observe(state, self.scan, np.array(self.hist), acc)
        steer, speed, info = act(self.planner, self.pp, obs)
        self.hist.append((speed, steer))

        msg = AckermannDriveStamped()
        msg.header.stamp = self.node.get_clock().now().to_msg()
        msg.header.frame_id = "base_link"
        msg.drive.steering_angle = float(steer)
        msg.drive.speed = float(speed)
        self.drive_pub.publish(msg)
        self.lat_ms.append((time.perf_counter() - t0) * 1e3)

        self.publish_markers(info, obs)
        self.n_tick += 1
        if self.n_tick <= self.debug_ticks:
            th = np.degrees(np.arctan2(info["path_xy"][:, 1], info["path_xy"][:, 0])).round(0)
            gt = "" if self.gt is None else f" gt ({self.gt[0]:.2f}, {self.gt[1]:.2f}, {math.degrees(self.gt[2]):.0f}°)"
            self.node.get_logger().info(
                f"[{self.n_tick}] pf ({x:.2f}, {y:.2f}, {math.degrees(yaw):.0f}°){gt} v {v:.2f} cmd {speed:.2f} "
                f"steer {steer:+.3f} rl_y {obs['rl'][1:8:2, 1].round(2)} th {th[:6]} nobs {int(obs['obs_mask'].sum())} "
                f"scan_min {np.nanmin(self.scan):.2f}")
        if self.n_tick % 100 == 0:
            self.node.get_logger().info(f"v {v:.2f} cmd {speed:.2f} steer {steer:+.3f} "
                                        f"latency {np.mean(self.lat_ms):.1f} ms")

    # ---------------------------------------------------------------- markers
    def marker(self, mtype, ns, stamp, mid=0):
        mk = Marker(type=mtype, ns=ns, id=mid, action=Marker.ADD)
        mk.header.frame_id, mk.header.stamp = self.scan_frame, stamp
        mk.pose.orientation.w = 1.0
        return mk

    def publish_markers(self, info, obs):
        stamp = self.node.get_clock().now().to_msg()
        arr = MarkerArray()
        pl = self.planner
        if self.n_samples > 0 and pl.last["samples"] is not None:
            w = pl.last["weights"].numpy()
            top = np.argsort(-w)[: self.n_samples]
            xy = polar_to_xy(pl.last["samples"][top, :, 0], pl.cost.radii).numpy()
            wn = w[top] / max(w.max(), 1e-12)
            mk = self.marker(Marker.LINE_LIST, "samples", stamp)
            mk.scale.x = 0.012
            for pts, wi in zip(xy, wn):
                verts = np.vstack([[0.0, 0.0], pts])
                c = rgba(1.0, 0.3, 1.0, 0.15 + 0.85 * wi)
                for p0, p1 in zip(verts[:-1], verts[1:]):
                    mk.points += [Point(x=float(p0[0]), y=float(p0[1]), z=0.25), Point(x=float(p1[0]), y=float(p1[1]), z=0.25)]
                    mk.colors += [c, c]
            arr.markers.append(mk)

        verts = np.vstack([[0.0, 0.0], info["path_xy"]])
        vs = np.concatenate([info["path_v"][:1], info["path_v"]])
        mk = self.marker(Marker.LINE_STRIP, "plan", stamp)
        mk.scale.x = 0.06
        mk.points = [Point(x=float(a), y=float(b), z=0.3) for a, b in verts]
        mk.colors = [speed_color(s) for s in vs]
        arr.markers.append(mk)

        mk = self.marker(Marker.SPHERE, "lookahead", stamp)
        mk.pose.position.x, mk.pose.position.y, mk.pose.position.z = float(info["target"][0]), float(info["target"][1]), 0.3
        mk.scale.x = mk.scale.y = mk.scale.z = 0.16
        mk.color = rgba(0.1, 1.0, 1.0)
        arr.markers.append(mk)

        mk = self.marker(Marker.POINTS, "detected_obstacles", stamp)
        mk.scale.x = mk.scale.y = 0.05
        mk.color = rgba(1.0, 0.1, 0.6)
        mk.points = [Point(x=float(a), y=float(b), z=0.12) for a, b in obs["obs"][obs["obs_mask"]]]
        arr.markers.append(mk)
        self.mk_pub.publish(arr)

    def stop(self):
        msg = AckermannDriveStamped()
        msg.drive.speed = 0.0
        self.drive_pub.publish(msg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/p60")
    ap.add_argument("--ckpt", default="ckpt_003000.pt")
    ap.add_argument("--pp", nargs="*", default=[], help="PP 파라미터 덮어쓰기 key=value (기본: 학습 설정 그대로)")
    ap.add_argument("--scan-topic", dest="scan_topic", default="/scan")
    ap.add_argument("--pose-topic", dest="pose_topic", default="/car_state/pose")
    ap.add_argument("--odom-topic", dest="odom_topic", default="/car_state/odom")
    ap.add_argument("--drive-topic", dest="drive_topic", default="/drive")
    ap.add_argument("--samples", type=int, default=32, help="RViz에 그릴 샘플 경로 수 (0 = 안 그림)")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--debug", type=int, default=0, help="처음 N 스텝 상태를 매 스텝 로그")
    a = ap.parse_args()
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    rclpy.init()
    node = rclpy.create_node("mppi_planner")
    planner_node = MppiPlannerNode(node, a)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            planner_node.stop()
            node.destroy_node()
            rclpy.shutdown()


if __name__ == "__main__":
    main()
