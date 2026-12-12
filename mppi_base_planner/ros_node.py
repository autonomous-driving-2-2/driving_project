#!/usr/bin/env python3
"""MPPI 플래너 ROS2 노드: 경로만 만들고, 추종은 race_stack C++ PP (또는 controller/learned/student_node.py) 가 한다.

  받는 토픽  /scan (LaserScan 1080 빔), /car_state/pose (PoseStamped, 측위), /car_state/odom (Odometry),
             /drive (AckermannDriveStamped, 컨트롤러가 낸 명령 → 모델 입력의 최근 명령 3 개)
  내는 토픽  /local_waypoints (f110_msgs/WpntArray, map 좌표: x, y, s, v, ψ, κ), /mppi_planner/markers (RViz)

20 Hz 타이머마다: 관측 (world.World.observe, gym 과 같은 계산) → planner.Planner.plan → path_to_waypoints.
gym 과 다른 점: 위치·헤딩 = 측위 추정, 속도 = odom (vx, vy, ω), 가속도 = odom 속도 차분 + ω × v (모델 입력엔 안 씀).

    source /opt/ros/humble/setup.bash && source <race_stack>/install/setup.bash
    python3 ros_node.py --map berlin                                 # configs/drive.yaml + checkpoint.pt
    python3 ros_node.py --map berlin --set cost.weights.collision=30 planner.K_eval=256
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

from mppi_sampling import polar_to_xy
from planner import load_planner, path_to_waypoints

HERE = Path(__file__).resolve().parent


# yaw_of 함수는 김민호 담당
def yaw_of(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


# rgba 함수는 김민호 담당
def rgba(r, g, b, a=1.0):
    return ColorRGBA(r=float(r), g=float(g), b=float(b), a=float(a))


# speed_color 함수는 김민호 담당
def speed_color(v, vmax=9.0):
    t = min(max(v / vmax, 0.0), 1.0)          # 파랑 (느림) → 초록 → 노랑 (빠름)
    return rgba(min(1.0, 2 * t), min(1.0, 0.4 + t), max(0.0, 1.0 - 2 * t))


# to_msg 함수는 최영진 담당 (#7 local_waypoints 의 WpntArray 부분을 김민호가 옮김)
def to_msg(wp: np.ndarray, stamp):
    """path_to_waypoints 결과 (N, 8) → WpntArray."""
    from f110_msgs.msg import Wpnt, WpntArray

    out = WpntArray()
    out.header.frame_id, out.header.stamp = "map", stamp
    for i, (x, y, vx, _, s, kappa, psi, _) in enumerate(wp):
        w = Wpnt()
        w.id, w.x_m, w.y_m, w.s_m = i, float(x), float(y), float(s)
        w.vx_mps, w.psi_rad, w.kappa_radpm = float(vx), float(psi), float(kappa)
        out.wpnts.append(w)
    return out


# MppiPlannerNode 클래스는 김민호 담당
class MppiPlannerNode:
    # __init__ 함수는 김민호 담당
    def __init__(self, node, a):
        from f110_msgs.msg import WpntArray

        self.node = node
        torch.set_num_threads(a.threads)
        sets = list(a.set) + ([f"track.race_stack={a.race_stack}"] if a.race_stack else [])
        self.world, self.planner, cfg = load_planner(a.config, a.checkpoint, a.map, sets)
        pl, c = self.planner, self.planner.cost
        node.get_logger().info(f"planner {a.checkpoint} map {self.world.map_name} K {pl.K} noise {pl.noise} "
                               f"λ {float(pl.log_lam.exp()):.2f} gap {cfg['planner'].get('gap')} set {sets}")
        node.get_logger().info("cost w " + " ".join(f"{f}={float(w):g}" for f, w in zip(c.features, c.w)))
        self.n_samples = a.samples
        self.scan, self.scan_frame, self.pose, self.odom = None, "laser", None, None
        self.hist = deque([(0.0, 0.0)] * self.world.hist_len, maxlen=self.world.hist_len)
        self.last_command = (0.0, 0.0)                # (속도, 조향) 컨트롤러가 마지막으로 낸 명령
        self.prev_bv, self.prev_t = None, None
        self.lat_ms = deque(maxlen=200)
        self.n_tick = 0

        node.create_subscription(LaserScan, a.scan_topic, self.on_scan, qos_profile_sensor_data)
        node.create_subscription(PoseStamped, a.pose_topic, self.on_pose, 10)
        node.create_subscription(Odometry, a.odom_topic, self.on_odom, 10)
        node.create_subscription(AckermannDriveStamped, a.drive_topic, self.on_drive, 10)
        self.wp_pub = node.create_publisher(WpntArray, "/local_waypoints", 10)
        self.mk_pub = node.create_publisher(MarkerArray, "/mppi_planner/markers", 10)
        # 주기: --rate [Hz] (기본 = 학습 control_dt, 20 Hz). 더 빨리 돌려도 명령 이력 (모델 입력) 은 학습 때처럼
        # control_dt 간격으로만 쌓는다 (이력 3 개 = 150 ms 범위 유지).
        self.period = 1.0 / a.rate if a.rate and a.rate > 0 else self.world.dt
        self.hist_t = None
        node.create_timer(self.period, self.tick)

    # ------------------------------------------------------------ callbacks
    # on_scan 함수는 김민호 담당
    def on_scan(self, m: LaserScan):
        self.scan = np.asarray(m.ranges, dtype=np.float64)
        self.scan_frame = m.header.frame_id or "laser"

    # on_pose 함수는 김민호 담당
    def on_pose(self, m: PoseStamped):
        p = m.pose
        self.pose = (p.position.x, p.position.y, yaw_of(p.orientation))

    # on_odom 함수는 김민호 담당
    def on_odom(self, m: Odometry):
        t = m.twist.twist
        self.odom = (t.linear.x, t.linear.y, t.angular.z)

    # on_drive 함수는 최영진 담당 (#7)
    def on_drive(self, m: AckermannDriveStamped):
        self.last_command = (m.drive.speed, m.drive.steering_angle)

    # ----------------------------------------------------------------- tick
    # tick 함수는 김민호 담당
    def tick(self):
        if self.scan is None or self.pose is None or self.odom is None:
            return
        if self.scan.shape[0] != self.world.num_beams:
            self.node.get_logger().error(f"scan has {self.scan.shape[0]} beams, planner expects "
                                         f"{self.world.num_beams}", throttle_duration_sec=5.0)
            return
        t0 = time.perf_counter()
        vx, vy, wz = self.odom
        bv = np.array([vx, vy])
        dv = np.zeros(2) if self.prev_bv is None else (bv - self.prev_bv) / max(t0 - self.prev_t, 1e-3)
        acc = np.array([dv[0] - wz * vy, dv[1] + wz * vx])
        self.prev_bv, self.prev_t = bv, t0

        obs = self.world.observe(self.pose, (vx, vy), self.scan, np.array(self.hist), acc)
        xy, speeds = self.planner.plan(obs)
        try:
            wp = path_to_waypoints(xy, speeds, self.pose, self.world.offset)
        except ValueError as exc:
            self.node.get_logger().error(str(exc), throttle_duration_sec=2.0)
            return
        self.wp_pub.publish(to_msg(wp, self.node.get_clock().now().to_msg()))
        if self.hist_t is None or t0 - self.hist_t >= self.world.dt - 0.25 * self.period:
            self.hist.append(self.last_command)
            self.hist_t = t0
        self.lat_ms.append((time.perf_counter() - t0) * 1e3)
        self.publish_markers(xy, speeds)
        self.n_tick += 1
        if self.n_tick % 100 == 0:
            speed, steer = self.last_command
            self.node.get_logger().info(f"v {math.hypot(vx, vy):.2f} cmd {speed:.2f} steer {steer:+.3f} "
                                        f"latency {np.mean(self.lat_ms):.1f} ms")

    # ---------------------------------------------------------------- markers
    # marker 함수는 김민호 담당
    def marker(self, mtype, ns, stamp):
        mk = Marker(type=mtype, ns=ns, id=0, action=Marker.ADD)
        mk.header.frame_id, mk.header.stamp = self.scan_frame, stamp
        mk.pose.orientation.w = 1.0
        return mk

    # lines 함수는 김민호 담당
    def lines(self, mk, paths, colors, z):
        """라이다 기준 경로들 (차 원점부터 꺾은선) → LINE_LIST."""
        for pts, c in zip(paths, colors):
            verts = np.vstack([[0.0, 0.0], pts])
            for p0, p1 in zip(verts[:-1], verts[1:]):
                mk.points += [Point(x=float(p0[0]), y=float(p0[1]), z=z), Point(x=float(p1[0]), y=float(p1[1]), z=z)]
                mk.colors += [c, c]

    # publish_markers 함수는 김민호 담당
    def publish_markers(self, path_xy, path_v):
        """보라 = 가중치 상위 샘플 (진할수록 큼), 노랑 = 직전 묶음 유지 후보, 회색 = 다른 묶음, 굵은 선 = 최종 경로 (속도 색)."""
        stamp = self.node.get_clock().now().to_msg()
        arr = MarkerArray()
        pl = self.planner
        if self.n_samples > 0:
            w = pl.last["weights"].numpy()
            top = np.argsort(-w)[: self.n_samples]
            mk = self.marker(Marker.LINE_LIST, "samples", stamp)
            mk.scale.x = 0.012
            self.lines(mk, polar_to_xy(pl.last["samples"][top, :, 0], pl.cost.radii.cpu()).numpy(),
                       [rgba(1.0, 0.3, 1.0, 0.15 + 0.85 * wi) for wi in w[top] / max(w.max(), 1e-12)], 0.25)
            arr.markers.append(mk)
        sel = pl.selector
        if sel is not None and "group_means" in sel.last:
            gxy = polar_to_xy(sel.last["group_means"][:, :, 0], pl.cost.radii.cpu()).numpy()
            keep = [g for g in range(len(gxy)) if g != sel.last["best"]]
            mk = self.marker(Marker.LINE_LIST, "groups", stamp)
            mk.scale.x = 0.03
            self.lines(mk, gxy[keep], [rgba(1.0, 0.9, 0.1, 0.9) if g == sel.last["hold"] else rgba(0.7, 0.7, 0.7, 0.7)
                                       for g in keep], 0.28)
            arr.markers.append(mk)
        mk = self.marker(Marker.LINE_STRIP, "plan", stamp)
        mk.scale.x = 0.06
        mk.points = [Point(x=float(x), y=float(y), z=0.3) for x, y in np.vstack([[0.0, 0.0], path_xy])]
        mk.colors = [speed_color(s) for s in np.r_[path_v[:1], path_v]]
        arr.markers.append(mk)
        self.mk_pub.publish(arr)


# main 함수는 김민호 담당
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", nargs="+", default=[str(HERE / "configs/drive.yaml")])
    ap.add_argument("--checkpoint", default=str(HERE / "checkpoint.pt"))
    ap.add_argument("--map", default=None, help="레이스라인을 읽을 맵 (기본: 설정 track.map_name)")
    ap.add_argument("--race-stack", default=None, help="race_stack 폴더 (기본: sim/sim.yaml)")
    ap.add_argument("--set", nargs="*", default=[], help="설정 덮어쓰기 a.b=값")
    ap.add_argument("--scan-topic", default="/scan")
    ap.add_argument("--pose-topic", default="/car_state/pose")
    ap.add_argument("--odom-topic", default="/car_state/odom")
    ap.add_argument("--drive-topic", default="/drive")
    ap.add_argument("--samples", type=int, default=32, help="RViz 에 그릴 샘플 경로 수 (0 = 안 그림)")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--rate", type=float, default=0.0, help="플래너 주기 [Hz] (0 = 학습 control_dt, 20 Hz)")
    a = ap.parse_args()
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    rclpy.init()
    node = rclpy.create_node("mppi_planner")
    MppiPlannerNode(node, a)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            node.destroy_node()
            rclpy.shutdown()


if __name__ == "__main__":
    main()
