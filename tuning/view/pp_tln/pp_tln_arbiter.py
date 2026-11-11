#!/usr/bin/env python3
"""PP <-> TLN drive arbiter.

PP publishes on /drive_pp, TLN on /drive_tln; this node forwards exactly one of them
to /drive.

    PP  -> TLN : the state machine enters TRAILING (immediately)
    TLN -> PP  : state is no longer TRAILING AND the car is back near the raceline
                 (|d| < return_lateral_m, same idea as the state machine's
                 gb_ego_width_m = 0.4)

The current mode is published on /pp_tln/mode and every switch is logged.
"""

import rclpy
from ackermann_msgs.msg import AckermannDriveStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from std_msgs.msg import String


class PPTLNArbiter(Node):
    def __init__(self):
        super().__init__('pp_tln_arbiter')
        self.declare_parameter('trigger_state', 'StateType.TRAILING')
        self.declare_parameter('return_lateral_m', 0.4)
        self.trigger = self.get_parameter('trigger_state').value
        self.return_d = float(self.get_parameter('return_lateral_m').value)

        self.mode = 'PP'
        self.state = ''
        self.d = 0.0
        self.switches = 0

        self.pub = self.create_publisher(AckermannDriveStamped, '/drive', 10)
        self.mode_pub = self.create_publisher(String, '/pp_tln/mode', 10)
        self.create_subscription(AckermannDriveStamped, '/drive_pp', self.pp_cb, 10)
        self.create_subscription(AckermannDriveStamped, '/drive_tln', self.tln_cb, 10)
        self.create_subscription(String, '/state', self.state_cb, 10)
        self.create_subscription(Odometry, '/car_state/frenet/odom', self.frenet_cb, 10)
        self.create_timer(0.1, lambda: self.mode_pub.publish(String(data=self.mode)))
        self.get_logger().info(f'PP<->TLN arbiter: TLN on "{self.trigger}", '
                               f'back to PP when not trailing and |d| < {self.return_d} m')

    def frenet_cb(self, msg: Odometry):
        self.d = msg.pose.pose.position.y

    def state_cb(self, msg: String):
        self.state = msg.data
        if self.mode == 'PP' and self.state == self.trigger:
            self.switch('TLN')
        elif self.mode == 'TLN' and self.state != self.trigger and abs(self.d) < self.return_d:
            self.switch('PP')

    def switch(self, mode: str):
        self.switches += 1
        self.get_logger().info(f'-> {mode}  (state={self.state.replace("StateType.", "")}, d={self.d:+.2f} m, '
                               f'switch #{self.switches})')
        self.mode = mode

    def pp_cb(self, msg):
        if self.mode == 'PP':
            self.pub.publish(msg)

    def tln_cb(self, msg):
        if self.mode == 'TLN':
            self.pub.publish(msg)


def main():
    rclpy.init()
    node = PPTLNArbiter()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == '__main__':
    main()
