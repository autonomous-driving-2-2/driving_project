#!/usr/bin/env python3
"""race_stack ROS2 시뮬레이션(또는 실차)에서 MPPI planner + Pure Pursuit 로 주행하는 노드.

기본 모드에서는 TLN(tln_inference)처럼 controller 자리를 대신한다: race_stack의 controller(head_to_head)는 띄우지 않는다.

    --cpp-pp: map 기준 /car_state/pose를 사용하고 /local_waypoints를 발행한다.
    외부 PP만 /drive를 발행하고 이 노드는 해당 명령을 관측 이력에 사용한다.

    받는 토픽: /scan (LaserScan), /car_state/pose (PoseStamped, PF/EKF), /car_state/odom (Odometry)
    내는 토픽: /drive (AckermannDriveStamped), /mppi_planner/markers (MarkerArray, 시각화)

20 Hz(학습 제어 주기 0.05 s)로 최신 스캔·위치·속도를 받아:
  관측 (environment.World.observe 와 동일) → 정책 + MPPI 경로 → PP → /drive

Gym 평가와 다른 점: 위치·헤딩 = PF 추정값, 속도 = odom (vx, vy, ω), 가속도 = odom 속도 차분 + ω×v.

    source /opt/ros/humble/setup.bash && source <race_stack>/install/setup.bash
    python3 ros_node.py                      # 기본: 이 폴더의 config.yaml + checkpoint.pt
"""

import argparse
import math
import signal
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import yaml

import rclpy
from ackermann_msgs.msg import AckermannDriveStamped
from geometry_msgs.msg import Point, PoseStamped
from nav_msgs.msg import Odometry
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from std_msgs.msg import ColorRGBA
from visualization_msgs.msg import Marker, MarkerArray

from mppi_sampling import polar_to_xy, prepare_noise
from planner import act, load


def yaw_of(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def rgba(r, g, b, a=1.0):
    return ColorRGBA(r=float(r), g=float(g), b=float(b), a=float(a))


def speed_color(v, vmax=9.0):
    t = min(max(v / vmax, 0.0), 1.0)          # 파랑(느림) → 초록 → 노랑(빠름)
    return rgba(min(1.0, 2 * t), min(1.0, 0.4 + t), max(0.0, 1.0 - 2 * t))


def local_waypoints(xy, speeds, pose, offset, stamp):
    """Convert ordered lidar-frame samples to map-frame PP waypoints."""
    from f110_msgs.msg import Wpnt, WpntArray

    xy = np.asarray(xy, dtype=float)
    speeds = np.asarray(speeds, dtype=float)
    if xy.ndim != 2 or xy.shape[1] != 2 or len(xy) < 2 or speeds.shape != (len(xy),):
        raise ValueError("expected two or more XY samples with one speed each")
    if not np.isfinite(xy).all() or not np.isfinite(speeds).all():
        raise ValueError("non-finite planned path")
    # Include the base origin; World.observe uses a forward-aligned lidar.
    local = np.vstack(([0., 0.], xy + [offset, 0.]))
    speed = np.r_[speeds[0], speeds]
    keep = np.r_[True, np.linalg.norm(np.diff(local, axis=0), axis=1) > 1e-6]
    local, speed = local[keep], speed[keep]
    if len(local) < 3:
        raise ValueError("insufficient distinct samples for curvature")
    x, y, yaw = pose
    co, si = math.cos(yaw), math.sin(yaw)
    points = local @ np.array([[co, si], [-si, co]]) + [x, y]
    segments = np.diff(points, axis=0)
    length = np.linalg.norm(segments, axis=1)
    distance = np.r_[0., np.cumsum(length)]
    # Signed inverse circumradius from three consecutive points.
    before, after = segments[:-1], segments[1:]
    chord = np.linalg.norm(before + after, axis=1)
    if np.any(chord < 1e-6) or np.any(length < 1e-6):
        raise ValueError("degenerate planned path")
    cross = before[:, 0]*after[:, 1] - before[:, 1]*after[:, 0]
    middle = 2 * cross / (length[:-1] * length[1:] * chord)
    curvature = np.r_[middle[0], middle, middle[-1]]
    headings = np.unwrap(np.arctan2(segments[:, 1], segments[:, 0]))
    heading = np.r_[headings[0], (headings[:-1]+headings[1:])/2, headings[-1]]
    result = WpntArray()
    result.header.frame_id = "map"
    result.header.stamp = stamp
    for i, (px, py) in enumerate(points):
        w = Wpnt()
        w.id = i
        w.x_m, w.y_m = float(px), float(py)
        w.s_m = float(distance[i])
        w.vx_mps = float(max(0., speed[i]))
        w.psi_rad = float(math.atan2(math.sin(heading[i]), math.cos(heading[i])))
        w.kappa_radpm = float(curvature[i])
        result.wpnts.append(w)
    return result


class MppiPlannerNode:
    def __init__(self, node, a):
        self.node = node
        torch.set_num_threads(a.threads)
        self.world, self.planner, self.pp, cfg = load(a.config, a.checkpoint, a.race_stack, a.pp)
        # sampling-config 연결은 양진우 담당. 기존 모델·비용·제어기 설정은 변경하지 않음.
        if getattr(a, "sampling_config", None):
            with open(a.sampling_config, encoding="utf-8") as stream:
                sampling = yaml.safe_load(stream)
            prepare_noise(sampling, self.planner.cost.radii, dtype=self.planner.cost.radii.dtype)
            self.planner.noise = sampling
        if a.lam is not None:
            self.planner.log_lam = torch.tensor(math.log(a.lam))   # MPPI 온도 λ 덮어쓰기
        if a.K is not None:
            self.planner.K = a.K                                   # MPPI 샘플 수 덮어쓰기
        c = self.planner.cost
        if a.bubble_radius is not None:
            c.bubble_radius = a.bubble_radius
        if a.collision_margin is not None:
            c.collision_margin = a.collision_margin
        if a.collision_w is not None:
            c.w[c.features.index("collision")] = a.collision_w
        node.get_logger().info(f"MPPI K {self.planner.K} bubble {c.bubble_radius} collision margin {c.collision_margin} "
                               f"w {float(c.w[c.features.index('collision')]):.2f}")
        node.get_logger().info(f"MPPI lambda {float(self.planner.log_lam.exp()):.2f}")
        if a.gap:
            from gap_select import GapSelector
            self.planner.selector = GapSelector(self.planner.cost.radii, self.world.beam_angles, a.gap_jump, a.hold_bonus)
            node.get_logger().info(f"gap select ON (jump {a.gap_jump} m, hold_bonus {a.hold_bonus})")
        self.dt = self.world.dt
        self.n_samples = a.samples
        node.get_logger().info(f"planner {a.checkpoint} (K {self.planner.K}, noise {self.planner.noise}, "
                               f"race_stack {cfg['track']['race_stack']})")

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
        self.drive_pub = None
        self.waypoint_pub = None
        self.last_command = (0.0, 0.0)
        if a.cpp_pp:
            from f110_msgs.msg import WpntArray
            self.waypoint_pub = node.create_publisher(WpntArray, "/local_waypoints", 10)
            node.create_subscription(AckermannDriveStamped, a.drive_topic, self.on_drive, 10)
        else:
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

    def on_drive(self, m: AckermannDriveStamped):
        self.last_command = (m.drive.speed, m.drive.steering_angle)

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
        if self.scan.shape[0] != self.world.num_beams:
            self.node.get_logger().error(f"scan has {self.scan.shape[0]} beams, planner expects "
                                         f"{self.world.num_beams}", throttle_duration_sec=5.0)
            return
        t0 = time.perf_counter()
        x, y, yaw = self.pose
        vx, vy, wz = self.odom
        v = math.hypot(vx, vy)
        bv = np.array([vx, vy])
        now = time.perf_counter()
        if self.prev_bv is None:
            dv = np.zeros(2)
        else:
            dv = (bv - self.prev_bv) / max(now - self.prev_t, 1e-3)
        acc = np.array([dv[0] - wz * vy, dv[1] + wz * vx])
        self.prev_bv, self.prev_t = bv, now

        obs = self.world.observe((x, y, yaw), (vx, vy), self.scan, np.array(self.hist), acc)
        if self.waypoint_pub is not None:
            xy, speeds = self.planner.plan(obs)
            try:
                points = local_waypoints(xy, speeds, self.pose, self.world.offset,
                                         self.node.get_clock().now().to_msg())
            except ValueError as exc:
                self.node.get_logger().error(str(exc), throttle_duration_sec=2.0)
                return
            self.waypoint_pub.publish(points)
            info = {"path_xy": xy, "path_v": speeds}
            speed, steer = self.last_command
        else:
            steer, speed, info = act(self.planner, self.pp, obs)
            msg = AckermannDriveStamped()
            msg.header.stamp = self.node.get_clock().now().to_msg()
            msg.header.frame_id = "base_link"
            msg.drive.steering_angle = float(steer)
            msg.drive.speed = float(speed)
            self.drive_pub.publish(msg)
        self.hist.append((speed, steer))
        self.lat_ms.append((time.perf_counter() - t0) * 1e3)

        self.publish_markers(info, obs)
        self.n_tick += 1
        if self.n_tick <= self.debug_ticks:
            th = np.degrees(np.arctan2(info["path_xy"][:, 1], info["path_xy"][:, 0])).round(0)
            gt = "" if self.gt is None else f" gt ({self.gt[0]:.2f}, {self.gt[1]:.2f}, {math.degrees(self.gt[2]):.0f}°)"
            self.node.get_logger().info(
                f"[{self.n_tick}] pf ({x:.2f}, {y:.2f}, {math.degrees(yaw):.0f}°){gt} v {v:.2f} cmd {speed:.2f} "
                f"steer {steer:+.3f} rl_y {obs['rl'][1:8:2, 1].round(2)} th {th[:6]} "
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

        sel = getattr(pl, "selector", None)
        if sel is not None and "group_means" in sel.last:
            # 그룹별 후보 경로 (고른 것 = 아래 plan 선). 노랑 = 직전 그룹 유지 후보, 회색 = 나머지
            gxy = polar_to_xy(sel.last["group_means"][:, :, 0], pl.cost.radii).numpy()
            mk = self.marker(Marker.LINE_LIST, "groups", stamp)
            mk.scale.x = 0.03
            for g, pts in enumerate(gxy):
                if g == sel.last["best"]:
                    continue
                c = rgba(1.0, 0.9, 0.1, 0.9) if g == sel.last["hold"] else rgba(0.7, 0.7, 0.7, 0.7)
                verts_g = np.vstack([[0.0, 0.0], pts])
                for p0, p1 in zip(verts_g[:-1], verts_g[1:]):
                    mk.points += [Point(x=float(p0[0]), y=float(p0[1]), z=0.28), Point(x=float(p1[0]), y=float(p1[1]), z=0.28)]
                    mk.colors += [c, c]
            arr.markers.append(mk)

        verts = np.vstack([[0.0, 0.0], info["path_xy"]])
        vs = np.concatenate([info["path_v"][:1], info["path_v"]])
        mk = self.marker(Marker.LINE_STRIP, "plan", stamp)
        mk.scale.x = 0.06
        mk.points = [Point(x=float(a), y=float(b), z=0.3) for a, b in verts]
        mk.colors = [speed_color(s) for s in vs]
        arr.markers.append(mk)

        if "target" in info:
            mk = self.marker(Marker.SPHERE, "lookahead", stamp)
            mk.pose.position.x, mk.pose.position.y, mk.pose.position.z = float(info["target"][0]), float(info["target"][1]), 0.3
            mk.scale.x = mk.scale.y = mk.scale.z = 0.16
            mk.color = rgba(0.1, 1.0, 1.0)
            arr.markers.append(mk)

        self.mk_pub.publish(arr)

    def stop(self):
        if self.drive_pub is None:
            return
        msg = AckermannDriveStamped()
        msg.drive.speed = 0.0
        self.drive_pub.publish(msg)


def _opt(cast):
    """런치에서 'none'(기본값)이면 덮어쓰지 않음 → 체크포인트/설정 값 그대로."""
    return lambda x: None if str(x).lower() in ("none", "") else cast(x)


def main():
    ap = argparse.ArgumentParser()
    here = Path(__file__).resolve().parent
    ap.add_argument("--config", default=str(here / "config.yaml"))
    ap.add_argument("--checkpoint", default=str(here / "checkpoint.pt"))
    ap.add_argument("--sampling-config", default=None, help="공간 노이즈 YAML 설정 (생략하면 기존 noise 그대로)")
    ap.add_argument("--race-stack", dest="race_stack", default=None,
                    help="race_stack 폴더 (기본: config.yaml 의 track.race_stack)")
    ap.add_argument("--pp", nargs="*", default=[], help="PP 파라미터 덮어쓰기 key=value (기본: 학습 설정 그대로)")
    ap.add_argument("--scan-topic", dest="scan_topic", default="/scan")
    ap.add_argument("--pose-topic", dest="pose_topic", default="/car_state/pose")
    ap.add_argument("--odom-topic", dest="odom_topic", default="/car_state/odom")
    ap.add_argument("--drive-topic", dest="drive_topic", default="/drive")
    ap.add_argument("--cpp-pp", action="store_true", help="Publish map-frame /local_waypoints for the external C++ PP controller")
    ap.add_argument("--gap", type=lambda x: str(x).lower() in ("1", "true", "yes"), default=False,
                    help="그룹 선택 MPPI (gap_select.py): 장애물 좌/우 그룹별 가중평균 후 최선 (true/false)")
    ap.add_argument("--K", type=_opt(int), default=None, help="MPPI 샘플 수 덮어쓰기 (기본: config K_eval)")
    ap.add_argument("--bubble-radius", dest="bubble_radius", type=_opt(float), default=None, help="bubble 반지름 [m] 덮어쓰기")
    ap.add_argument("--collision-margin", dest="collision_margin", type=_opt(float), default=None, help="collision 여유 [m] 덮어쓰기")
    ap.add_argument("--collision-w", dest="collision_w", type=_opt(float), default=None, help="collision 가중치 덮어쓰기")
    ap.add_argument("--lam", type=_opt(float), default=None, help="MPPI 온도 λ 덮어쓰기 (기본: 체크포인트 값)")
    ap.add_argument("--hold-bonus", dest="hold_bonus", type=float, default=5.0, help="직전 선택 그룹 cost 가산점")
    ap.add_argument("--gap-jump", dest="gap_jump", type=float, default=0.3, help="덩어리 경계: 이웃 빔 거리 차 [m]")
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
