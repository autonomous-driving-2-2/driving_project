#!/usr/bin/env python3
"""학습 컨트롤러 student ROS 노드. 플래너 경로를 따라가며 /drive 를 낸다.

입력 (실차에서 얻을 수 있는 것만, 속도 GT 안 씀):
  /scan                 LaserScan 1080 빔 → 4 칸마다 270 빔 → 1D CNN
  IMU (기본 /vesc/sensors/imu/raw)  yaw rate, ax, ay — 틱 사이에 받은 값 평균
  최근 명령 3 스텝 (이 노드가 낸 조향, 속도)
  /local_waypoints      MPPI 플래너 경로 (map 좌표) → /car_state/pose 로 차 좌표 변환, 앞 11 점 (x, y, v)
출력: /drive AckermannDriveStamped, 40 Hz (C++ controller_manager 와 같은 주기).

    python3 student_node.py [--checkpoint ../../share_student/student_rl_g7_a15.pt] --imu-mode vr

--imu-mode
  raw     IMU 메시지 그대로 (실차 IMU = 구심 가속도 포함, 학습 때 흉내낸 것과 같은 물리량)
  bridge  f1tenth gym_bridge 의 IMU 는 차체 속도 (vx, vy) 의 단순 미분이라 구심 항 (v·r) 이 없음.
          시뮬레이션 시험용으로만: /car_state/odom 속도로 구심 항을 더해 실차 IMU 와 같은 양으로 맞춤.
  vr      ay = odom vx · yaw rate (슬립 무시). 학습 때 STUDENT_IMU=ros 로 만든 모델 전용.
"""

import argparse
import math
import time
from collections import deque
from pathlib import Path

import numpy as np
import rclpy
from ackermann_msgs.msg import AckermannDriveStamped
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu, LaserScan

from student import load_student, make_obs, path_ego


# yaw_of 함수는 김민호 담당
def yaw_of(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


# StudentNode 클래스는 김민호 담당
class StudentNode:
    # __init__ 함수는 김민호 담당
    def __init__(self, node, a):
        from f110_msgs.msg import WpntArray
        self.node, self.a = node, a
        self.ctrl = load_student(a.checkpoint)
        self.scan = self.pose = self.wp = None
        self.wp_t = 0.0
        self.imu_buf = []
        self.imu_last = np.zeros(3)
        self.odom = (0.0, 0.0)
        self.hist = deque([(0.0, 0.0)] * 3, maxlen=3)
        self.ms = deque(maxlen=400)
        node.create_subscription(LaserScan, a.scan_topic, self.on_scan, qos_profile_sensor_data)
        node.create_subscription(Imu, a.imu_topic, self.on_imu, qos_profile_sensor_data)
        node.create_subscription(PoseStamped, a.pose_topic, self.on_pose, 10)
        node.create_subscription(WpntArray, a.wp_topic, self.on_wp, 10)
        node.create_subscription(Odometry, a.odom_topic, self.on_odom, 10)     # imu_mode bridge 보정 + 진단 기록용 (네트워크 입력 아님)
        self.pub = node.create_publisher(AckermannDriveStamped, a.drive_topic, 10)
        node.create_timer(1.0 / a.rate, self.tick)
        self.n = 0
        self.rec = [] if a.record else None
        node.get_logger().info(f"student {a.checkpoint}  imu {a.imu_topic} ({a.imu_mode})  {a.rate} Hz → {a.drive_topic}")

    # on_scan 함수는 김민호 담당 (라이다 각도 계산 2줄은 최영진)
    def on_scan(self, m):
        r = np.asarray(m.ranges, dtype=np.float32)
        self.scan = np.nan_to_num(r, nan=10.0, posinf=10.0, neginf=0.0)
        if getattr(self, "ang", None) is None or len(self.ang) != len(r):
            self.ang = m.angle_min + m.angle_increment * np.arange(len(r))

    # on_imu 함수는 김민호 담당
    def on_imu(self, m):
        ax, ay = m.linear_acceleration.x, m.linear_acceleration.y
        r = m.angular_velocity.z
        if self.a.imu_mode == "bridge":                  # 구심 항 보충 (시뮬 브리지 전용)
            vx, vy = self.odom
            ax, ay = ax - vy * r, ay + vx * r
        elif self.a.imu_mode == "vr":                    # 학습 STUDENT_IMU=ros 와 매칭: ay = v·yaw rate
            ay = self.odom[0] * r
        self.imu_buf.append((r, ax, ay))

    # on_odom 함수는 김민호 담당
    def on_odom(self, m):
        self.odom = (m.twist.twist.linear.x, m.twist.twist.linear.y)

    # on_pose 함수는 김민호 담당
    def on_pose(self, m):
        p = m.pose
        self.pose = (p.position.x, p.position.y, yaw_of(p.orientation))

    # on_wp 함수는 김민호 담당
    def on_wp(self, m):
        if len(m.wpnts) < 2:
            return
        self.wp = np.array([[w.x_m, w.y_m, w.vx_mps] for w in m.wpnts], dtype=np.float64)
        self.wp_t = time.monotonic()

    # restart 함수는 최영진 담당 (#14 정지 재출발)
    def restart(self, steer, speed):
        """정지 교착 해소: 차가 restart_after 초 넘게 서 있고 네트워크가 속도를 안 내면, 조향 방향 앞이
        restart_clear [m] 넘게 비어 있을 때만 restart_speed 로 천천히 출발 (조향은 네트워크 그대로)."""
        if self.a.restart_speed <= 0 or getattr(self, "ang", None) is None:
            return speed
        dt = 1.0 / self.a.rate
        c = float(np.clip(steer, -0.5, 0.5))                       # 조향 쪽으로 기운 앞 부채꼴 (±0.35 rad)
        cone = np.abs(self.ang - c) < 0.35
        clear = bool(cone.any()) and float(self.scan[cone].min()) > self.a.restart_clear
        self.rs_t = max(getattr(self, "rs_t", 0.0) - dt, 0.0)
        if self.rs_t > 0:                                           # 재출발 직후: 저속 제한, 조향 쪽이 막히면 정지
            return min(speed, 2.0 * self.a.restart_speed) if clear else 0.0
        stopped = abs(self.odom[0]) < 0.2 and speed < self.a.restart_speed
        self.stall_t = getattr(self, "stall_t", 0.0) + dt if stopped else 0.0
        if self.stall_t >= self.a.restart_after and clear:
            self.rs_t, self.stall_t = 1.0, 0.0
            return max(speed, self.a.restart_speed)
        return speed

    # publish 함수는 김민호 담당
    def publish(self, steer, speed):
        msg = AckermannDriveStamped()
        msg.header.stamp = self.node.get_clock().now().to_msg()
        msg.header.frame_id = "base_link"
        msg.drive.steering_angle = float(steer)
        msg.drive.speed = float(speed)
        self.pub.publish(msg)

    # tick 함수는 김민호 담당 (restart 호출은 최영진)
    def tick(self):
        if self.imu_buf:
            self.imu_last = np.mean(np.asarray(self.imu_buf), 0)
            self.imu_buf = []
        if self.scan is None or self.pose is None or self.wp is None:
            return
        if time.monotonic() - self.wp_t > self.a.wp_timeout:        # 경로가 끊기면 정지
            self.publish(self.hist[-1][0], 0.0)
            return
        t0 = time.perf_counter()
        sc, vec = make_obs(self.scan, self.imu_last, list(self.hist), path_ego(self.wp, self.pose, self.ctrl.n_path))
        steer, speed = self.ctrl(sc, vec)
        speed = min(speed, self.a.v_max)
        speed = self.restart(steer, speed)
        self.publish(steer, speed)
        if self.rec is not None:                    # 입력 분포 진단용 (gym 학습 데이터와 비교)
            self.rec.append((sc, vec, np.array([steer, speed], np.float32), time.monotonic() - self.wp_t, time.monotonic(),
                             np.array([*self.pose, *self.odom], np.float32), self.wp.astype(np.float32)[:40]))
        self.hist.append((steer, speed))
        self.ms.append((time.perf_counter() - t0) * 1e3)
        self.n += 1
        if self.n % 200 == 0:
            self.node.get_logger().info(f"student {np.mean(self.ms):.2f} ms/tick  cmd steer {steer:+.3f} speed {speed:.2f}  "
                                        f"imu r {self.imu_last[0]:+.2f} ax {self.imu_last[1]:+.2f} ay {self.imu_last[2]:+.2f}  wp {len(self.wp)}")


# main 함수는 김민호 담당 (--restart-* 인자는 최영진)
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=str(Path(__file__).resolve().parents[2] / "share_student" / "student_rl_g7_a15.pt"))
    ap.add_argument("--scan-topic", default="/scan")
    ap.add_argument("--imu-topic", default="/vesc/sensors/imu/raw")
    ap.add_argument("--imu-mode", default="bridge", choices=["raw", "bridge", "vr"])
    ap.add_argument("--odom-topic", default="/car_state/odom")
    ap.add_argument("--pose-topic", default="/car_state/pose")
    ap.add_argument("--wp-topic", default="/local_waypoints")
    ap.add_argument("--drive-topic", default="/drive")
    ap.add_argument("--rate", type=float, default=40.0)
    ap.add_argument("--wp-timeout", type=float, default=0.5)
    ap.add_argument("--v-max", type=float, default=14.0)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--restart-speed", type=float, default=1.0, help="정지 교착 때 출발 속도 [m/s] (0 = 끔)")
    ap.add_argument("--restart-after", type=float, default=0.5, help="이 시간 [s] 넘게 서 있으면 재출발 검토")
    ap.add_argument("--restart-clear", type=float, default=0.5, help="조향 쪽 앞 라이다 최소 거리 [m] 이상일 때만 출발")
    ap.add_argument("--record", default=None, help="종료 때 입력·출력 저장 (.npz) — gym 분포와 비교 진단용")
    a, _ = ap.parse_known_args()
    import torch
    torch.set_num_threads(a.threads)
    rclpy.init()
    node = rclpy.create_node("student_controller")
    sn = StudentNode(node, a)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if sn.rec:
            R = sn.rec
            np.savez_compressed(a.record, scan=np.stack([r[0] for r in R]), vec=np.stack([r[1] for r in R]),
                                y=np.stack([r[2] for r in R]), wp_age=np.array([r[3] for r in R]), t=np.array([r[4] for r in R]),
                                pose_odom=np.stack([r[5] for r in R]),
                                wp=np.stack([np.pad(r[6], ((0, 40 - len(r[6])), (0, 0)), mode="edge") for r in R]))
            print(f"saved {len(R)} ticks → {a.record}", flush=True)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
