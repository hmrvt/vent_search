"""
nav_node: where the vehicle thinks it is. A 7-state extended Kalman filter
(ventsearch.ekf: position, heading, gyro bias, compass deviation, current)
fusing gyro, speed through the water, DVL, compass and GPS. It also decides
when to surface for a GPS fix (every gps_every_m of travel).

Subscribes  /imu, /water_speed, /dvl, /compass/heading, /gps/fix
Publishes   /odom (nav_msgs/Odometry, map -> base_link, with covariance)
            TF map -> base_link
            /nav/path (nav_msgs/Path)
            /surface_request (std_msgs/Empty)

The filter initialises from the first GPS fix and compass heading.
"""
import numpy as np
import rclpy
from rclpy.node import Node

from std_msgs.msg import Float64, Empty
from geometry_msgs.msg import TwistWithCovarianceStamped, TransformStamped, PoseStamped
from sensor_msgs.msg import Imu, NavSatFix
from nav_msgs.msg import Odometry, Path
from tf2_ros import TransformBroadcaster

from ventsearch.ekf import NavCore

from .common import declare, to_sec, yaw_to_quat, Geo, FRAME_MAP, FRAME_BASE


class NavNode(Node):
    def __init__(self):
        super().__init__("nav_node")
        declare(self, "gps_every_m", 1000.0)
        self.gps_every = float(self.get_parameter("gps_every_m").value)
        self.geo = Geo()
        self.core = None
        self.fix = None
        self.heading = None
        self.U = 0.0
        self.t_last = None

        self.create_subscription(Imu, "/imu", self.on_imu, 50)
        self.create_subscription(Float64, "/water_speed", self.on_speed, 50)
        self.create_subscription(TwistWithCovarianceStamped, "/dvl", self.on_dvl, 50)
        self.create_subscription(Float64, "/compass/heading", self.on_compass, 50)
        self.create_subscription(NavSatFix, "/gps/fix", self.on_gps, 10)
        self.pub_odom = self.create_publisher(Odometry, "/odom", 50)
        self.pub_path = self.create_publisher(Path, "/nav/path", 1)
        self.pub_surface = self.create_publisher(Empty, "/surface_request", 10)
        self.tf = TransformBroadcaster(self)
        self.path = Path()
        self.path.header.frame_id = FRAME_MAP
        self.last_path_xy = None

    # ------------------------------------------------------------ sensors
    def on_speed(self, msg):
        self.U = msg.data

    def on_compass(self, msg):
        self.heading = msg.data
        if self.core is not None:
            self.core.on_compass(msg.data)
        self.maybe_init()

    def on_gps(self, msg):
        x, y = self.geo.to_xy(msg.latitude, msg.longitude)
        if self.core is None:
            self.fix = (x, y)
            self.maybe_init()
            return
        self.core.on_gps(x, y)
        self.get_logger().info(f"GPS fix; position uncertainty now {self.core.ekf.sigma_xy:.1f} m")

    def on_dvl(self, msg):
        if self.core is not None:
            self.core.on_dvl((msg.twist.twist.linear.x, msg.twist.twist.linear.y), self.U)

    def on_imu(self, msg):
        if self.core is None:
            return
        t = to_sec(msg.header.stamp)
        if self.t_last is None or t <= self.t_last:
            self.t_last = t
            return
        dt = t - self.t_last
        self.t_last = t
        self.core.on_imu(msg.angular_velocity.z, self.U, dt)
        if self.core.wants_surface():
            self.pub_surface.publish(Empty())
        self.publish(msg.header.stamp)

    def maybe_init(self):
        if self.core is None and self.fix is not None and self.heading is not None:
            self.core = NavCore(self.fix[0], self.fix[1], self.heading, gps_every_m=self.gps_every)
            self.get_logger().info(f"navigation initialised at ({self.fix[0]:.0f}, {self.fix[1]:.0f}) m")

    # ------------------------------------------------------------ outputs
    def publish(self, stamp):
        x, y, psi = self.core.ekf.pose
        P = self.core.ekf.P
        o = Odometry()
        o.header.stamp = stamp
        o.header.frame_id = FRAME_MAP
        o.child_frame_id = FRAME_BASE
        o.pose.pose.position.x, o.pose.pose.position.y = x, y
        q = yaw_to_quat(psi)
        o.pose.pose.orientation.x, o.pose.pose.orientation.y, o.pose.pose.orientation.z, o.pose.pose.orientation.w = q
        cov = [0.0] * 36
        cov[0], cov[1], cov[6], cov[7] = P[0, 0], P[0, 1], P[1, 0], P[1, 1]
        cov[5], cov[30], cov[35] = P[0, 2], P[2, 0], P[2, 2]
        cov[11], cov[31] = P[1, 2], P[2, 1]
        cov[14] = cov[21] = cov[28] = 1e6                    # z, roll, pitch not estimated
        o.pose.covariance = [float(c) for c in cov]
        self.pub_odom.publish(o)

        tf = TransformStamped()
        tf.header = o.header
        tf.child_frame_id = FRAME_BASE
        tf.transform.translation.x, tf.transform.translation.y = x, y
        tf.transform.rotation = o.pose.pose.orientation
        self.tf.sendTransform(tf)

        if self.last_path_xy is None or np.hypot(x - self.last_path_xy[0], y - self.last_path_xy[1]) > 5.0:
            ps = PoseStamped()
            ps.header = o.header
            ps.pose = o.pose.pose
            self.path.poses.append(ps)
            self.path.header.stamp = stamp
            if len(self.path.poses) % 10 == 0:
                self.pub_path.publish(self.path)
            self.last_path_xy = (x, y)


def main(args=None):
    rclpy.init(args=args)
    node = NavNode()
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
