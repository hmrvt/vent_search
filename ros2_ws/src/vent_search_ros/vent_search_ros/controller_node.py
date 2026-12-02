"""
controller_node: steers to the current waypoint using the ESTIMATED pose
(the vehicle never knows its true position). Yaw rate proportional to the
heading error, slowing for sharp turns and near the waypoint
(ventsearch.vehicle.HeadingController).

Subscribes  /odom, /waypoint (an empty frame_id means stop)
Publishes   /cmd_vel (geometry_msgs/Twist: linear.x speed, angular.z yaw rate)
"""
import rclpy
from rclpy.node import Node

from geometry_msgs.msg import Twist, PointStamped
from nav_msgs.msg import Odometry

from ventsearch.vehicle import HeadingController

from .common import declare, quat_to_yaw


class ControllerNode(Node):
    def __init__(self):
        super().__init__("controller_node")
        declare(self, "gain", 0.5)
        declare(self, "speed", 1.0)
        self.ctl = HeadingController(gain=float(self.get_parameter("gain").value),
                                     speed=float(self.get_parameter("speed").value))
        self.wp = None
        self.create_subscription(PointStamped, "/waypoint", self.on_wp, 10)
        self.create_subscription(Odometry, "/odom", self.on_odom, 50)
        self.pub = self.create_publisher(Twist, "/cmd_vel", 10)

    def on_wp(self, msg):
        self.wp = (msg.point.x, msg.point.y) if msg.header.frame_id else None

    def on_odom(self, msg):
        p = msg.pose.pose
        speed, rate = self.ctl.command((p.position.x, p.position.y, quat_to_yaw(p.orientation)), self.wp)
        cmd = Twist()
        cmd.linear.x, cmd.angular.z = speed, rate
        self.pub.publish(cmd)


def main(args=None):
    rclpy.init(args=args)
    node = ControllerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
