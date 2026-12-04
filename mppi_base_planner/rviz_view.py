#!/usr/bin/env python3
"""학습된 planner를 Gym 평가 루프(evaluate.py와 동일)로 실시간 주행시키며 RViz에 표시.

    source /opt/ros/humble/setup.bash
    cd /home/misys/forza_ws/mppi_base_planner
    python3 rviz_view.py --run runs/<name> --seed 2026 --laps 10
    python3 rviz_view.py --run runs/<name> --ckpt <ckpt>.pt --map berlin --gap --hold-bonus 20 --K 128
    rviz2 -d configs/mppi_base.rviz            # 다른 터미널 (source 후)

시각화 전용: ROS는 제어 루프에 들어가지 않는다. 토픽 /mppi_base/*, 프레임 mppi_base/*.
    /mppi_base/map      OccupancyGrid  맵
    /mppi_base/scan     LaserScan      Gym 원시 스캔 1080빔
    /mppi_base/markers  MarkerArray    레이스라인, 장애물, 차, 지나온 길(색=속도), 링(동심원),
                                       샘플 경로 상위 N개(진할수록 가중치 큼), 최종 경로(색=목표 속도),
                                       PP lookahead 점, 충돌 표시, 상태 글자,
                                       --gap: 그룹별 후보 경로 (회색 = 다른 그룹, 노랑 = 직전 그룹 후보)
"""

import argparse
import json
import math
import signal
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image

import rclpy
from geometry_msgs.msg import Point, TransformStamped
from nav_msgs.msg import OccupancyGrid
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import LaserScan
from std_msgs.msg import ColorRGBA
from tf2_ros import TransformBroadcaster
from visualization_msgs.msg import Marker, MarkerArray

from evaluate import Planner, evaluate
from gap_select import GapSelector
from mppi_sampling import polar_to_xy
from train import load_planner

MAP, BASE, LASER = "mppi_base/map", "mppi_base/base_link", "mppi_base/laser"


def quat(yaw):
    return 0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)


def rgba(r, g, b, a=1.0):
    return ColorRGBA(r=float(r), g=float(g), b=float(b), a=float(a))


def speed_color(v, vmax=9.0):
    t = min(max(v / vmax, 0.0), 1.0)          # 파랑(느림) → 초록 → 노랑(빠름)
    return rgba(min(1.0, 2 * t), min(1.0, 0.4 + t), max(0.0, 1.0 - 2 * t))


class Viz:
    def __init__(self, node, world, rate: float, n_samples: int):
        self.node, self.w, self.rate, self.n_samples = node, world, rate, n_samples
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.map_pub = node.create_publisher(OccupancyGrid, "/mppi_base/map", latched)
        self.scan_pub = node.create_publisher(LaserScan, "/mppi_base/scan", 10)
        self.mk_pub = node.create_publisher(MarkerArray, "/mppi_base/markers", 10)
        self.tf = TransformBroadcaster(node)
        cfg = world.sim_cfg
        self.fov, self.n_beams = float(cfg.sim.fov), int(cfg.sim.num_beams)
        self.path, self.events, self.last_lap, self.last_boxes, self.k = [], [], 0, None, 0
        self.t0_wall = None
        self.publish_map(cfg.paths.sim_map_stem)

    def publish_map(self, stem):
        meta = yaml.safe_load(open(stem + ".yaml"))
        img = np.array(Image.open(str(Path(stem).parent / meta["image"])).convert("L"), dtype=np.float64)
        p = (255.0 - img) / 255.0 if not meta.get("negate", 0) else img / 255.0
        occ = np.full(img.shape, -1, dtype=np.int8)
        occ[p > meta["occupied_thresh"]] = 100
        occ[p < meta["free_thresh"]] = 0
        occ = np.flipud(occ)
        m = OccupancyGrid()
        m.header.frame_id = MAP
        m.header.stamp = self.node.get_clock().now().to_msg()
        m.info.resolution = float(meta["resolution"])
        m.info.width, m.info.height = int(occ.shape[1]), int(occ.shape[0])
        m.info.origin.position.x, m.info.origin.position.y = float(meta["origin"][0]), float(meta["origin"][1])
        m.info.origin.orientation.w = 1.0
        m.data = occ.reshape(-1).tolist()
        self.map_pub.publish(m)

    def marker(self, mtype, ns, frame, stamp, mid=0):
        mk = Marker(type=mtype, ns=ns, id=mid, action=Marker.ADD)
        mk.header.frame_id, mk.header.stamp = frame, stamp
        mk.pose.orientation.w = 1.0
        return mk

    def __call__(self, info: dict):
        if not rclpy.ok():
            raise KeyboardInterrupt
        stamp = self.node.get_clock().now().to_msg()
        x = info["state"]
        px, py, yaw, v = float(x[0]), float(x[1]), float(x[4]), float(x[3])
        if info["lap"] != self.last_lap:
            self.path, self.events, self.last_lap = [], [], info["lap"]
        self.path = (self.path + [(px, py, v)])[-600:]
        if info["event"]:
            self.events.append((px, py, info["event"]))

        t = TransformStamped()
        t.header.stamp, t.header.frame_id, t.child_frame_id = stamp, MAP, BASE
        t.transform.translation.x, t.transform.translation.y = px, py
        (t.transform.rotation.x, t.transform.rotation.y, t.transform.rotation.z, t.transform.rotation.w) = quat(yaw)
        tl = TransformStamped()
        tl.header.stamp, tl.header.frame_id, tl.child_frame_id = stamp, BASE, LASER
        tl.transform.translation.x = self.w.offset
        tl.transform.rotation.w = 1.0
        self.tf.sendTransform([t, tl])

        sc = LaserScan()
        sc.header.stamp, sc.header.frame_id = stamp, LASER
        sc.angle_min, sc.angle_max = -self.fov / 2, self.fov / 2
        sc.angle_increment = self.fov / (self.n_beams - 1)
        sc.range_min, sc.range_max = 0.0, 30.0
        sc.ranges = [float(r) for r in info["scan_raw"]]
        self.scan_pub.publish(sc)

        arr = MarkerArray()
        changed = info["boxes"] is not self.last_boxes
        if changed:
            arr.markers.append(Marker(ns="obstacles", action=Marker.DELETEALL))
            self.last_boxes = info["boxes"]
        self.k = (self.k + 1) % 20
        if self.k == 1 or changed:
            rl = self.w.raceline
            mk = self.marker(Marker.LINE_STRIP, "raceline", MAP, stamp)
            mk.scale.x = 0.03
            mk.color = rgba(0.6, 0.6, 0.6, 0.8)
            xs, ys = rl.x.tolist(), rl.y.tolist()
            mk.points = [Point(x=a, y=b) for a, b in zip(xs + xs[:1], ys + ys[:1])]
            arr.markers.append(mk)
            for i, (bx, by, th, ln, wd) in enumerate(info["boxes"]):
                mk = self.marker(Marker.CUBE, "obstacles", MAP, stamp, i)
                mk.pose.position.x, mk.pose.position.y, mk.pose.position.z = float(bx), float(by), 0.1
                (mk.pose.orientation.x, mk.pose.orientation.y, mk.pose.orientation.z,
                 mk.pose.orientation.w) = quat(float(th))
                mk.scale.x, mk.scale.y, mk.scale.z = float(ln), float(wd), 0.2
                mk.color = rgba(0.85, 0.35, 0.15)
                arr.markers.append(mk)

        for mid, (off, length, col) in enumerate([(0.0, 0.58, rgba(0.2, 0.45, 0.9, 0.5)),
                                                   (self.w.offset, 0.33, rgba(1.0, 1.0, 1.0, 0.35))]):
            mk = self.marker(Marker.CUBE, "car", BASE, stamp, mid)
            mk.pose.position.x, mk.pose.position.z = off, 0.06 + 0.02 * mid
            mk.scale.x, mk.scale.y, mk.scale.z = length, 0.31, 0.1
            mk.color = col
            arr.markers.append(mk)

        mk = self.marker(Marker.LINE_STRIP, "driven", MAP, stamp)
        mk.scale.x = 0.04
        mk.points = [Point(x=a, y=b, z=0.02) for a, b, _ in self.path]
        mk.colors = [speed_color(s) for _, _, s in self.path]
        arr.markers.append(mk)

        planner = info["planner"]
        radii = planner.cost.radii.numpy()
        # 링 (라이다 기준 동심원, 전방 ±90°)
        mk = self.marker(Marker.LINE_LIST, "rings", LASER, stamp)
        mk.scale.x = 0.01
        mk.color = rgba(0.7, 0.7, 0.7, 0.25)
        ang = np.linspace(-math.pi / 2, math.pi / 2, 25)
        for r in radii:
            for a0, a1 in zip(ang[:-1], ang[1:]):
                mk.points += [Point(x=r * math.cos(a0), y=r * math.sin(a0), z=0.01),
                              Point(x=r * math.cos(a1), y=r * math.sin(a1), z=0.01)]
        arr.markers.append(mk)

        # 샘플 경로: 가중치 상위 n_samples개 (진할수록 가중치 큼)
        last = planner.last
        mk = self.marker(Marker.LINE_LIST, "samples", LASER, stamp)
        mk.scale.x = 0.012
        if last["samples"] is not None and self.n_samples > 0:
            w = last["weights"].numpy()
            top = np.argsort(-w)[: self.n_samples]
            xy = polar_to_xy(last["samples"][top, :, 0], planner.cost.radii).numpy()
            wn = w[top] / max(w.max(), 1e-12)
            for pts, wi in zip(xy, wn):
                verts = np.vstack([[0.0, 0.0], pts])
                c = rgba(1.0, 0.3, 1.0, 0.15 + 0.85 * wi)
                for a, b in zip(verts[:-1], verts[1:]):
                    mk.points += [Point(x=float(a[0]), y=float(a[1]), z=0.25), Point(x=float(b[0]), y=float(b[1]), z=0.25)]
                    mk.colors += [c, c]
        arr.markers.append(mk)

        # 그룹 선택(--gap): 그룹별 후보 경로. 고른 것은 아래 plan 선
        mk = self.marker(Marker.LINE_LIST, "groups", LASER, stamp)
        mk.scale.x = 0.03
        sel = getattr(planner, "selector", None)
        if sel is not None and "group_means" in sel.last:
            gxy = polar_to_xy(sel.last["group_means"][:, :, 0], planner.cost.radii).numpy()
            for g, pts in enumerate(gxy):
                if g == sel.last["best"]:
                    continue
                c = rgba(1.0, 0.9, 0.1, 0.9) if g == sel.last["hold"] else rgba(0.7, 0.7, 0.7, 0.7)
                verts = np.vstack([[0.0, 0.0], pts])
                for a, b in zip(verts[:-1], verts[1:]):
                    mk.points += [Point(x=float(a[0]), y=float(a[1]), z=0.28), Point(x=float(b[0]), y=float(b[1]), z=0.28)]
                    mk.colors += [c, c]
        arr.markers.append(mk)

        # 최종 경로 (가중평균, 색 = 목표 속도)
        pi = info["info"]
        verts = np.vstack([[0.0, 0.0], pi["path_xy"]])
        vs = np.concatenate([pi["path_v"][:1], pi["path_v"]])
        mk = self.marker(Marker.LINE_STRIP, "plan", LASER, stamp)
        mk.scale.x = 0.06
        mk.points = [Point(x=float(a), y=float(b), z=0.3) for a, b in verts]
        mk.colors = [speed_color(s) for s in vs]
        arr.markers.append(mk)
        mk = self.marker(Marker.SPHERE_LIST, "plan_points", LASER, stamp)
        mk.scale.x = mk.scale.y = mk.scale.z = 0.09
        mk.points = [Point(x=float(a), y=float(b), z=0.3) for a, b in pi["path_xy"]]
        mk.colors = [speed_color(s) for s in pi["path_v"]]
        arr.markers.append(mk)

        # PP lookahead 점 (--latency 모드엔 없음)
        if "target" in pi:
            mk = self.marker(Marker.SPHERE, "lookahead", LASER, stamp)
            mk.pose.position.x, mk.pose.position.y, mk.pose.position.z = float(pi["target"][0]), float(pi["target"][1]), 0.3
            mk.scale.x = mk.scale.y = mk.scale.z = 0.16
            mk.color = rgba(0.1, 1.0, 1.0)
            arr.markers.append(mk)

        arr.markers.append(Marker(ns="events", action=Marker.DELETEALL))
        for i, (ex, ey, kind) in enumerate(self.events):
            mk = self.marker(Marker.SPHERE, "events", MAP, stamp, i)
            mk.pose.position.x, mk.pose.position.y, mk.pose.position.z = ex, ey, 0.15
            mk.scale.x = mk.scale.y = mk.scale.z = 0.3
            mk.color = rgba(1.0, 0.0, 0.0, 0.8) if kind == "obstacle" else rgba(0.2, 0.5, 1.0, 0.8)
            arr.markers.append(mk)

        recs = info["records"]
        clean = sum(1 for r in recs if r.clean)
        lastlap = f"  last {recs[-1].time:.2f}s {'clean' if recs[-1].clean else 'FAIL'}" if recs else ""
        mk = self.marker(Marker.TEXT_VIEW_FACING, "status", BASE, stamp)
        mk.pose.position.z = 1.0
        mk.scale.z = 0.3
        mk.color = rgba(1.0, 1.0, 1.0)
        mk.text = (f"lap {info['lap']}  {info['lap_t']:.1f}s  v {v:.1f}  cmd {info['speed']:.1f}  " +
                   (f"L1 {pi['l1']:.2f}  " if 'l1' in pi else '') + f"clean {clean}/{len(recs)}{lastlap}")
        arr.markers.append(mk)
        self.mk_pub.publish(arr)

        now = time.perf_counter()
        if self.t0_wall is None or info["event"]:
            self.t0_wall, self.t0_sim = now, info["t"]
        wait = (info["t"] - self.t0_sim) / self.rate - (now - self.t0_wall)
        if wait > 0:
            time.sleep(wait)
        rclpy.spin_once(self.node, timeout_sec=0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--ckpt", default=None, help="기본: 학습이 고른 selected.json")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--laps", type=int, default=10)
    ap.add_argument("--rate", type=float, default=1.0, help="1.0 = 실시간, 0.5 = 절반 속도")
    ap.add_argument("--samples", type=int, default=32, help="그릴 샘플 경로 수 (가중치 상위)")
    ap.add_argument("--mode", default="mppi", choices=["mppi", "mean"])
    ap.add_argument("--obstacles", type=int, default=9, help="랩마다 놓을 장애물 수 (0 = 장애물 없음)")
    ap.add_argument("--pp", nargs="*", default=[], help="PP 파라미터 덮어쓰기 key=value (기본: 학습 설정 그대로)")
    ap.add_argument("--map", default=None, help="주행할 맵 (기본: 학습 설정의 첫 맵)")
    ap.add_argument("--controller", default=None, choices=["python", "cpp_pp"], help="PP 종류 (기본: 학습 설정)")
    ap.add_argument("--cpp", nargs="*", default=[], help="C++ PP 포팅판 파라미터 덮어쓰기 key=value (예: m_l1=0.45)")
    ap.add_argument("--lam", type=float, default=None, help="MPPI 온도 λ 덮어쓰기 (기본: 체크포인트 값)")
    ap.add_argument("--K", type=int, default=None, help="MPPI 샘플 수 덮어쓰기")
    ap.add_argument("--cost-p", nargs="*", default=[], help="PathCost 파라미터 덮어쓰기 name=value (예: bubble_radius=0.25)")
    ap.add_argument("--cost-w", nargs="*", default=[], help="PathCost 가중치 덮어쓰기 name=value (예: collision=3)")
    ap.add_argument("--gap", action="store_true", help="그룹 선택 MPPI (gap_select.py)")
    ap.add_argument("--hold-bonus", type=float, default=5.0, help="직전 선택 그룹 cost 가산점")
    ap.add_argument("--gap-jump", type=float, default=0.3, help="덩어리 경계: 이웃 빔 거리 차 [m]")
    ap.add_argument("--hold-mode", default="exact", choices=["exact", "partial", "frac", "soft"], help="직전 그룹 유지 방식 (gap_select)")
    ap.add_argument("--hold-tau", type=float, default=0.1, help="hold_mode soft: 경로 유사도 폭 τ [m²]")
    ap.add_argument("--hold-world", action="store_true", help="직전 경로를 지금 차 기준으로 옮겨 그룹 비교")
    ap.add_argument("--noise", default=None, help="샘플링 노이즈 덮어쓰기 (예: mixbs5_vshift)")
    ap.add_argument("--sigma-min", type=float, nargs=2, default=None, help="샘플링 σ 하한 (θ, v)")
    ap.add_argument("--latency", type=float, nargs=2, default=None, metavar=("MEAN_MS", "STD_MS"), help="ROS 타이밍 흉내 (evaluate.py 와 같음)")
    ap.add_argument("--pp-hz", type=float, default=40.0)
    ap.add_argument("--start-back", type=float, default=0.5)
    ap.add_argument("--ctrl", default="pp", choices=["pp", "teacher"], help="pp = C++ PP, teacher = 제어 MPPI (--latency 필요)")
    ap.add_argument("--ctrl-opt", nargs="*", default=[], help="teacher 파라미터 key=value")
    ap.add_argument("--student", default=None, help="학습 컨트롤러 student 체크포인트 (--ctrl teacher 와 같이)")
    a = ap.parse_args()
    torch.set_num_threads(2)
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    run = Path(a.run)
    world, model, cost, log_lam, pp, ck, cfg = load_planner(run, a.ckpt, a.pp, map_name=a.map, controller=a.controller)
    if a.cpp:
        from train import make_pp
        cfg["cpp_pp"] = dict(cfg.get("cpp_pp", {})) | {k: yaml.safe_load(v) for k, v in (kv.split("=") for kv in a.cpp)}
        pp = make_pp(cfg, world)
    if a.lam is not None:
        log_lam = torch.tensor(math.log(a.lam))
    for kv in a.cost_p:
        k, v = kv.split("=")
        assert hasattr(cost, k), f"PathCost에 {k} 없음"
        setattr(cost, k, yaml.safe_load(v))
    for kv in a.cost_w:
        k, v = kv.split("=")
        cost.w[cost.features.index(k)] = float(v)
    selector = GapSelector(cost.radii, world.beam_angles, a.gap_jump, a.hold_bonus) if a.gap else None
    if selector is not None:
        selector.hold_mode, selector.hold_world = a.hold_mode, a.hold_world
        selector.hold_tau = a.hold_tau
    planner = Planner(model, cost, log_lam, a.K or cfg["planner"]["K_eval"], mode=a.mode,
                      sigma_min=a.sigma_min or cfg["planner"].get("sigma_min"), noise=a.noise or cfg["planner"].get("noise", "iid"),
                      selector=selector)
    import evaluate as E
    E.START_BACK = a.start_back
    if a.latency is not None:
        E.TIMING = {"mean": a.latency[0], "std": a.latency[1], "pp_period": 1e3 / a.pp_hz, "predict": 0.0}
    if a.ctrl == "teacher":
        assert a.latency is not None, "--ctrl teacher 는 --latency 와 같이"
        from ctrl_teacher import CtrlTeacher
        veh = yaml.safe_load(open(Path(__file__).resolve().parent / "configs/step_mppi/default.yaml"))["vehicle"]
        E.CTRL = CtrlTeacher(veh, dt_c=1.0 / a.pp_hz, **{k: yaml.safe_load(v) for k, v in (kv.split("=") for kv in a.ctrl_opt)})
        if a.student:
            from student_ctrl import load_student
            E.STUDENT = {"net": load_student(a.student), "beta": 0.0, "record": None}
    print(f"ctrl {a.ctrl} {a.ctrl_opt}  student {a.student}  latency {a.latency}")
    print(f"checkpoint {ck}  map {world.map_name}  controller {cfg.get('controller', 'python')}  gap {a.gap}  cpp {cfg.get('cpp_pp', {})}")

    rclpy.init()
    node = rclpy.create_node("mppi_base_viz")
    viz = Viz(node, world, a.rate, a.samples)
    try:
        r = evaluate(world, planner, pp, a.seed, a.laps, count=a.obstacles, callback=viz, verbose=True)
        print(f"success {r['success_rate']}  mean clean lap {r['mean_clean_lap_s']}  "
              f"obstacle {r['collisions_obstacle']} wall {r['collisions_wall']} stuck {r['stuck']}")
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
