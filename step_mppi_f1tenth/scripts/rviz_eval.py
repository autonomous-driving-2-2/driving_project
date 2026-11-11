#!/usr/bin/env python3
"""Run the Gym evaluation loop (same as scripts/evaluate.py) in real time and show it in RViz.

    source /opt/ros/humble/setup.bash
    python3 scripts/rviz_eval.py --config configs/default.yaml configs/provisional_test.yaml configs/r5b_best.yaml \
        --checkpoint runs/r5b/ckpt_001500.pt --seed 2026 --laps 10
    rviz2 -d configs/step_mppi.rviz          # second terminal (also sourced)

Visualisation only: the controller and Gym run exactly as in evaluation (no ROS in the loop).
Everything is namespaced (topics /step_mppi/*, frames step_mppi/*) so it can coexist with the race_stack.

Published
    /step_mppi/map       OccupancyGrid  simulator map (transient local)
    /step_mppi/scan      LaserScan      raw 1080-beam Gym scan (frame step_mppi/laser)
    /step_mppi/markers   MarkerArray    raceline, obstacles, car body + collision box, driven path (colour = speed),
                                        detected obstacle points, MPPI candidate one-step predictions
                                        (colour = weight), collision markers, status text
    /step_mppi/futures   MarkerArray    predicted closed-loop futures (--future-*): from the current state the
                                        same loop as a training rollout (policy -> single-step MPPI -> model,
                                        LiDAR re-projected) is run N times with different sampling noise for H
                                        steps; cyan = clear, red = touches a detected obstacle, orange = a wall.
                                        Computed in a separate process every --future-period s of sim time
                                        (visualisation only, not used for control); a drawn future starts where
                                        the car was when it was requested (<= ~0.35 s ago).
    TF step_mppi/map -> step_mppi/base_link -> step_mppi/laser
"""

import argparse
import math
import signal
import sys
import multiprocessing as mp
import queue as queue_mod
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import rclpy  # noqa: E402
import rclpy.executors  # noqa: E402
from geometry_msgs.msg import Point, TransformStamped  # noqa: E402
from nav_msgs.msg import OccupancyGrid  # noqa: E402
from rclpy.qos import DurabilityPolicy, QoSProfile  # noqa: E402
from sensor_msgs.msg import LaserScan  # noqa: E402
from std_msgs.msg import ColorRGBA  # noqa: E402
from tf2_ros import TransformBroadcaster  # noqa: E402
from visualization_msgs.msg import Marker, MarkerArray  # noqa: E402

from step_mppi.config import load_config  # noqa: E402
from step_mppi.evaluation.runner import evaluate  # noqa: E402
from step_mppi.system import build_system  # noqa: E402
from step_mppi.dynamics.integrators import enable_compile  # noqa: E402
from step_mppi.training.checkpoint import load_checkpoint  # noqa: E402
from step_mppi.training.rollout import rollout  # noqa: E402
from step_mppi.types import PrivilegedInfo, TrainingBatch  # noqa: E402

MAP, BASE, LASER = "step_mppi/map", "step_mppi/base_link", "step_mppi/laser"


def quat(yaw):
    return 0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)


def rgba(r, g, b, a=1.0):
    return ColorRGBA(r=float(r), g=float(g), b=float(b), a=float(a))


def speed_color(v, vmax=8.0):
    t = min(max(v / vmax, 0.0), 1.0)          # blue (slow) -> green -> yellow (fast)
    return rgba(min(1.0, 2 * t), min(1.0, 0.4 + t), max(0.0, 1.0 - 2 * t))


class RvizPublisher:
    def __init__(self, node, system, cfg, rate: float, futures=None, period: float = 0.4):
        self.node, self.system, self.cfg, self.rate = node, system, cfg, rate
        self.futures, self.period, self.last_sent = futures, period, -1e9
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.map_pub = node.create_publisher(OccupancyGrid, "/step_mppi/map", latched)
        self.scan_pub = node.create_publisher(LaserScan, "/step_mppi/scan", 10)
        self.mk_pub = node.create_publisher(MarkerArray, "/step_mppi/markers", 10)
        self.tf = TransformBroadcaster(node)
        self.path: list = []
        self.events: list = []
        self.last_lap = 0
        self.last_boxes = None
        self.t0_wall = None
        self.static_every = 0
        self.lidar_offset = float(cfg.sim.lidar_offset)
        self.fov, self.n_beams = float(cfg.sim.fov), int(cfg.sim.num_beams)
        self.publish_map()

    # ------------------------------------------------------------------ static
    def publish_map(self):
        stem = self.cfg.paths.sim_map_stem
        meta = yaml.safe_load(open(stem + ".yaml"))
        img = np.array(Image.open(str(Path(stem).parent / meta["image"])).convert("L"), dtype=np.float64)
        p = (255.0 - img) / 255.0 if not meta.get("negate", 0) else img / 255.0
        occ = np.full(img.shape, -1, dtype=np.int8)
        occ[p > meta["occupied_thresh"]] = 100
        occ[p < meta["free_thresh"]] = 0
        occ = np.flipud(occ)                      # image row 0 is the top; grid row 0 is the origin
        m = OccupancyGrid()
        m.header.frame_id = MAP
        m.header.stamp = self.node.get_clock().now().to_msg()
        m.info.resolution = float(meta["resolution"])
        m.info.width, m.info.height = int(occ.shape[1]), int(occ.shape[0])
        m.info.origin.position.x, m.info.origin.position.y = float(meta["origin"][0]), float(meta["origin"][1])
        m.info.origin.orientation.w = 1.0
        m.data = occ.reshape(-1).tolist()
        self.map_pub.publish(m)

    def raceline_marker(self, stamp):
        rl = self.system.raceline
        mk = Marker(type=Marker.LINE_STRIP, ns="raceline", id=0, action=Marker.ADD)
        mk.header.frame_id, mk.header.stamp = MAP, stamp
        mk.scale.x = 0.03
        mk.color = rgba(0.6, 0.6, 0.6, 0.8)
        mk.pose.orientation.w = 1.0
        xs, ys = rl.x.tolist(), rl.y.tolist()
        mk.points = [Point(x=x, y=y, z=0.0) for x, y in zip(xs + xs[:1], ys + ys[:1])]
        return mk

    # ------------------------------------------------------------------ per step
    def __call__(self, info: dict):
        if not rclpy.ok():
            raise KeyboardInterrupt
        stamp = self.node.get_clock().now().to_msg()
        x = info["state"]
        px, py, yaw, v = float(x[0]), float(x[1]), float(x[4]), float(x[3])
        if info["lap"] != self.last_lap:
            self.path, self.events, self.last_lap = [], [], info["lap"]
        self.path.append((px, py, v))
        if len(self.path) > 600:
            self.path = self.path[-600:]
        if info["event"]:
            self.events.append((px, py, info["event"]))
        if self.futures is not None and not info["event"] and info["t"] - self.last_sent >= self.period:
            c = info["ctrl"]
            op = info["obstacle_points"]
            snap = (np.asarray(info["state"], dtype=np.float32), c.hist[0].numpy().copy(),
                    c.prev_bv[0].numpy().copy(), op[0].numpy().copy(), op[1].numpy().copy(),
                    np.asarray(info["scan"]).copy())
            try:                                   # keep only the newest snapshot
                self.futures.get_nowait()
            except queue_mod.Empty:
                pass
            self.futures.put_nowait(snap)
            self.last_sent = info["t"]

        # TF
        t = TransformStamped()
        t.header.stamp, t.header.frame_id, t.child_frame_id = stamp, MAP, BASE
        t.transform.translation.x, t.transform.translation.y = px, py
        q = quat(yaw)
        t.transform.rotation.x, t.transform.rotation.y, t.transform.rotation.z, t.transform.rotation.w = q
        tl = TransformStamped()
        tl.header.stamp, tl.header.frame_id, tl.child_frame_id = stamp, BASE, LASER
        tl.transform.translation.x = self.lidar_offset
        tl.transform.rotation.w = 1.0
        self.tf.sendTransform([t, tl])

        # scan
        sc = LaserScan()
        sc.header.stamp, sc.header.frame_id = stamp, LASER
        sc.angle_min, sc.angle_max = -self.fov / 2, self.fov / 2
        sc.angle_increment = self.fov / (self.n_beams - 1)
        sc.range_min, sc.range_max = 0.0, 30.0
        sc.ranges = [float(r) for r in info["scan"]]
        self.scan_pub.publish(sc)

        arr = MarkerArray()
        boxes_changed = info["boxes"] is not self.last_boxes
        if boxes_changed:
            arr.markers.append(Marker(ns="obstacles", action=Marker.DELETEALL))
            self.last_boxes = info["boxes"]
        self.static_every = (self.static_every + 1) % 20
        if self.static_every == 1 or boxes_changed:
            arr.markers.append(self.raceline_marker(stamp))
            for i, (bx, by, th, ln, wd) in enumerate(info["boxes"]):
                mk = Marker(type=Marker.CUBE, ns="obstacles", id=i, action=Marker.ADD)
                mk.header.frame_id, mk.header.stamp = MAP, stamp
                mk.pose.position.x, mk.pose.position.y, mk.pose.position.z = float(bx), float(by), 0.1
                (mk.pose.orientation.x, mk.pose.orientation.y, mk.pose.orientation.z,
                 mk.pose.orientation.w) = quat(float(th))
                mk.scale.x, mk.scale.y, mk.scale.z = float(ln), float(wd), 0.2
                mk.color = rgba(0.85, 0.35, 0.15)
                arr.markers.append(mk)

        # car body (0.58 x 0.31 around the CoG) and Gym's collision box (0.33 x 0.31 around the laser)
        for mid, (off, length, col) in enumerate([(0.0, 0.58, rgba(0.2, 0.45, 0.9, 0.5)),
                                                   (self.lidar_offset, 0.33, rgba(1.0, 1.0, 1.0, 0.35))]):
            mk = Marker(type=Marker.CUBE, ns="car", id=mid, action=Marker.ADD)
            mk.header.frame_id, mk.header.stamp = BASE, stamp
            mk.pose.position.x, mk.pose.position.z = off, 0.06 + 0.02 * mid
            mk.pose.orientation.w = 1.0
            mk.scale.x, mk.scale.y, mk.scale.z = length, 0.31, 0.1
            mk.color = col
            arr.markers.append(mk)

        # driven path, colour = speed
        mk = Marker(type=Marker.LINE_STRIP, ns="path", id=0, action=Marker.ADD)
        mk.header.frame_id, mk.header.stamp = MAP, stamp
        mk.scale.x = 0.04
        mk.pose.orientation.w = 1.0
        mk.points = [Point(x=a, y=b, z=0.02) for a, b, _ in self.path]
        mk.colors = [speed_color(s) for _, _, s in self.path]
        arr.markers.append(mk)

        # MPPI candidates: one-step predicted positions, colour = softmax weight
        mp = info["out"].mppi
        ns_xy = mp.next_states[0, :, :2].numpy()
        w = mp.weights[0].numpy()
        w = w / max(w.max(), 1e-12)
        mk = Marker(type=Marker.POINTS, ns="mppi_candidates", id=0, action=Marker.ADD)
        mk.header.frame_id, mk.header.stamp = MAP, stamp
        mk.scale.x = mk.scale.y = 0.05
        mk.pose.orientation.w = 1.0
        mk.points = [Point(x=float(a), y=float(b), z=0.3) for a, b in ns_xy]   # above the car body
        mk.colors = [rgba(1.0, 1.0 - wi, 1.0 - wi, 0.3 + 0.7 * wi) for wi in w]
        arr.markers.append(mk)

        # detected obstacle points (what the policy's obstacle channel and the MPPI cost see)
        op = info["obstacle_points"]
        mk = Marker(type=Marker.POINTS, ns="detected_obstacle_points", id=0, action=Marker.ADD)
        mk.header.frame_id, mk.header.stamp = MAP, stamp
        mk.scale.x = mk.scale.y = 0.04
        mk.pose.orientation.w = 1.0
        mk.color = rgba(1.0, 0.1, 0.6)
        if op is not None:
            pts, mask = op[0].numpy(), op[1].numpy()
            mk.points = [Point(x=float(a), y=float(b), z=0.12) for a, b in pts[mask]]
        arr.markers.append(mk)

        # collision / stuck markers of this lap
        arr.markers.append(Marker(ns="events", action=Marker.DELETEALL))
        for i, (ex, ey, kind) in enumerate(self.events):
            mk = Marker(type=Marker.SPHERE, ns="events", id=i, action=Marker.ADD)
            mk.header.frame_id, mk.header.stamp = MAP, stamp
            mk.pose.position.x, mk.pose.position.y, mk.pose.position.z = ex, ey, 0.15
            mk.pose.orientation.w = 1.0
            mk.scale.x = mk.scale.y = mk.scale.z = 0.3
            mk.color = rgba(1.0, 0.0, 0.0, 0.8) if kind == "obstacle" else rgba(0.2, 0.5, 1.0, 0.8)
            arr.markers.append(mk)

        # status text
        recs = info["records"]
        clean = sum(1 for r in recs if r.clean)
        last = f"  last lap {recs[-1].time:.2f}s {'clean' if recs[-1].clean else 'FAIL'}" if recs else ""
        mk = Marker(type=Marker.TEXT_VIEW_FACING, ns="status", id=0, action=Marker.ADD)
        mk.header.frame_id, mk.header.stamp = BASE, stamp
        mk.pose.position.z = 1.0
        mk.pose.orientation.w = 1.0
        mk.scale.z = 0.3
        mk.color = rgba(1.0, 1.0, 1.0)
        mk.text = (f"lap {info['lap']}  {info['lap_t']:.1f}s  v {v:.1f} m/s  clean {clean}/{len(recs)}{last}")
        arr.markers.append(mk)
        self.mk_pub.publish(arr)

        # real-time pacing (sim time / rate)
        now = time.perf_counter()
        if self.t0_wall is None or info["event"]:
            self.t0_wall, self.t0_sim = now, info["t"]
        wait = (info["t"] - self.t0_sim) / self.rate - (now - self.t0_wall)
        if wait > 0:
            time.sleep(wait)
        rclpy.spin_once(self.node, timeout_sec=0.0)


class FuturePredictor:
    """Predicted closed-loop futures from one state snapshot (runs inside the futures process)."""

    def __init__(self, node, system, n: int, horizon: int, samples: int):
        self.node, self.s, self.n, self.h, self.k = node, system, n, horizon, samples
        self.pub = node.create_publisher(MarkerArray, "/step_mppi/futures", 10)
        self.v_scale = float(system.cfg.objective.reference_speed_scale)
        self.gen = torch.Generator().manual_seed(0)

    @torch.no_grad()
    def predict(self, x, hist, prev_bv, opts, omask, scan):
        s, n = self.s, self.n
        x, hist, prev_bv = (torch.as_tensor(a, dtype=torch.float32) for a in (x, hist, prev_bv))
        opts, omask = torch.as_tensor(opts), torch.as_tensor(omask)
        pooled = s.lidar.preprocess_scan(scan)
        pts, mask = s.lidar.scan_world_points(pooled, x[[0, 1, 4]].numpy())
        rep = lambda t: t.unsqueeze(0).expand(n, *t.shape).clone()  # noqa: E731
        batch = TrainingBatch(
            x0=rep(x), lidar=rep(torch.from_numpy(pooled)), lidar_points=rep(torch.from_numpy(pts)),
            lidar_mask=rep(torch.from_numpy(mask)), cmd_history0=rep(hist), body_vel0=rep(prev_bv),
            s0=rep(s.raceline.frenet(x[:2])[0]),
            privileged=PrivilegedInfo(torch.zeros(n, 1, 5), torch.zeros(n, 1, dtype=torch.bool)),
            obstacle_points=rep(opts), obstacle_mask=rep(omask))
        ro, _ = rollout(s, batch, self.h, self.k, self.v_scale, self.gen)
        xs = ro.states                                                   # (n, H+1, 7)
        c_obs = s.footprint.point_clearance(xs, opts.expand(n, 1, *opts.shape), omask.expand(n, 1, -1)).min(1).values
        c_wall = s.footprint.wall_clearance(xs, s.map_geom).min(1).values
        return xs[..., :2].numpy(), c_obs.numpy(), c_wall.numpy()

    def publish(self, xy, c_obs, c_wall):
        stamp = self.node.get_clock().now().to_msg()
        arr = MarkerArray()
        for i in range(xy.shape[0]):
            mk = Marker(type=Marker.LINE_STRIP, ns="futures", id=i, action=Marker.ADD)
            mk.header.frame_id, mk.header.stamp = MAP, stamp
            mk.scale.x = 0.025
            mk.pose.orientation.w = 1.0
            if c_obs[i] < 0:
                mk.color = rgba(1.0, 0.15, 0.15, 0.9)
            elif c_wall[i] < 0:
                mk.color = rgba(1.0, 0.6, 0.0, 0.9)
            else:
                mk.color = rgba(0.2, 0.9, 1.0, 0.45)
            mk.points = [Point(x=float(a), y=float(b), z=0.2) for a, b in xy[i]]
            arr.markers.append(mk)
        self.pub.publish(arr)


def futures_process(config, checkpoint, queue, n, horizon, samples, threads, compile_rk4):
    """Separate process (own GIL and torch threads) so the driving loop stays real time."""
    torch.set_num_threads(threads)
    cfg = load_config(*config)
    system = build_system(cfg)
    load_checkpoint(Path(checkpoint), system)
    if compile_rk4:
        enable_compile()
    rclpy.init()
    node = rclpy.create_node("step_mppi_futures")
    fp = FuturePredictor(node, system, n, horizon, samples)
    parent = mp.parent_process()
    try:
        while parent is None or parent.is_alive():      # exit on our own if the main process dies
            try:
                snap = queue.get(timeout=1.0)
            except queue_mod.Empty:
                continue
            if snap is None:
                break
            fp.publish(*fp.predict(*snap))
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    except Exception as e:                               # e.g. publishing while ROS is shutting down
        if rclpy.ok():
            raise
        print(f"futures process stopped: {e}")
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", nargs="+", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--laps", type=int, default=10)
    ap.add_argument("--rate", type=float, default=1.0, help="playback speed (1 = real time)")
    ap.add_argument("--samples", type=int, default=None)
    ap.add_argument("--future-rollouts", type=int, default=16, help="predicted futures to draw (0 = off)")
    ap.add_argument("--future-horizon", type=int, default=40, help="control steps (40 = 2 s)")
    ap.add_argument("--future-samples", type=int, default=32, help="MPPI K inside the predicted futures")
    ap.add_argument("--future-period", type=float, default=0.4, help="seconds (sim time) between redraws")
    ap.add_argument("--future-threads", type=int, default=4)
    ap.add_argument("--future-compile", action="store_true", help="torch.compile the RK4 step in the futures "
                    "process (faster after a ~30 s warm-up)")
    a = ap.parse_args()
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))   # clean stop on kill
    cfg = load_config(*a.config)
    system = build_system(cfg)
    load_checkpoint(Path(a.checkpoint), system)
    rclpy.init()
    node = rclpy.create_node("step_mppi_rviz")
    futures, proc = None, None
    if a.future_rollouts > 0:
        ctx = mp.get_context("spawn")
        futures = ctx.Queue(maxsize=1)
        proc = ctx.Process(target=futures_process, daemon=True,
                           args=(a.config, a.checkpoint, futures, a.future_rollouts, a.future_horizon,
                                 a.future_samples, a.future_threads, a.future_compile))
        proc.start()
    pub = RvizPublisher(node, system, cfg, a.rate, futures, a.future_period)
    out = Path(a.checkpoint).parent / "eval_rviz"
    try:
        r = evaluate(system, out, a.seed, a.laps, a.samples, record_trajectory=False, step_callback=pub)
        print({k: v for k, v in r.items() if k != "lap_records"})
    except KeyboardInterrupt:
        pass
    finally:
        if proc is not None:
            try:
                futures.put(None, timeout=1.0)
            except Exception:
                pass
            proc.join(timeout=3.0)
            if proc.is_alive():
                proc.terminate()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
