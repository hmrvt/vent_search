"""
search_node: the decision-making. Keeps the probability map of where vents
are, picks the next waypoint by expected information gain, flies close-up
boxes over likely vents, fits the plume model and reports vents
(ventsearch.search.SearchCore, the same code as the offline study).

Subscribes  /odom (estimated pose), /tracer, /current/heading, /surfaced
Publishes   /waypoint        geometry_msgs/PointStamped
            /vent_map        nav_msgs/OccupancyGrid   P(vent) per 10 m cell, 0-100
            /vent_reports    geometry_msgs/PoseArray  reported vents
            /vent_markers    visualization_msgs/MarkerArray
            /search/status   std_msgs/String
"""
import numpy as np
import rclpy
from rclpy.node import Node

from std_msgs.msg import Float64, Bool, String
from geometry_msgs.msg import PointStamped, PoseArray, Pose
from nav_msgs.msg import Odometry, OccupancyGrid
from visualization_msgs.msg import Marker, MarkerArray

from ventsearch.field import Field, habitat
from ventsearch.search import SearchCore

from .common import declare, FRAME_MAP


def drone_prior(field):
    mats, grass = habitat(field)
    if mats is None:
        return None
    w = 1.0 + 7.0 * np.sqrt(mats)
    w[grass] *= 0.2
    return w


class SearchNode(Node):
    def __init__(self):
        super().__init__("search_node")
        declare(self, "budget_m", 15000.0)
        declare(self, "closeup", True)
        declare(self, "drone_prior", True)
        declare(self, "p_inspect", 0.8)
        declare(self, "map_period_s", 10.0)      # sim time
        p = lambda n: self.get_parameter(n).value

        self.field = Field()
        prior = drone_prior(self.field) if p("drone_prior") else None
        self.core = SearchCore(self.field, prior=prior, closeup=bool(p("closeup")),
                               budget_m=float(p("budget_m")), p_inspect=float(p("p_inspect")))
        self.surfaced = False
        self.last_wp = None
        self.n_reports = 0
        self.finished_logged = False

        self.create_subscription(Odometry, "/odom", self.on_odom, 50)
        self.create_subscription(Float64, "/tracer", lambda m: self.core.on_tracer(m.data), 50)
        self.create_subscription(Float64, "/current/heading", lambda m: self.core.on_current(m.data), 50)
        self.create_subscription(Bool, "/surfaced", self.on_surfaced, 10)
        self.pub_wp = self.create_publisher(PointStamped, "/waypoint", 10)
        self.pub_map = self.create_publisher(OccupancyGrid, "/vent_map", 1)
        self.pub_reports = self.create_publisher(PoseArray, "/vent_reports", 10)
        self.pub_markers = self.create_publisher(MarkerArray, "/vent_markers", 10)
        self.pub_status = self.create_publisher(String, "/search/status", 10)
        self.create_timer(float(p("map_period_s")), self.publish_map)
        self.get_logger().info(
            f"search: budget {p('budget_m'):.0f} m, close-up {'on' if p('closeup') else 'off'}, "
            f"drone prior {'on' if prior is not None else 'off'}")

    def on_surfaced(self, msg):
        self.surfaced = msg.data

    def on_odom(self, msg):
        if self.surfaced:
            return
        x, y = msg.pose.pose.position.x, msg.pose.pose.position.y
        wp = self.core.on_pose(x, y)
        if wp is not None and wp != self.last_wp:
            m = PointStamped()
            m.header.stamp = msg.header.stamp
            m.header.frame_id = FRAME_MAP
            m.point.x, m.point.y = wp
            self.pub_wp.publish(m)
            self.last_wp = wp
            self.pub_status.publish(String(data=(
                f"{self.core.mode}: {self.core.dist:.0f} of {self.core.budget_m:.0f} m, "
                f"{len(self.core.reports)} vents reported")))
        if len(self.core.reports) != self.n_reports:
            self.n_reports = len(self.core.reports)
            x, y, _ = self.core.reports[-1]
            self.get_logger().info(f"vent reported at ({x:.0f}, {y:.0f}) m after {self.core.dist:.0f} m")
            self.publish_reports(msg.header.stamp)
        if self.core.done and not self.finished_logged:
            self.finished_logged = True
            self.pub_wp.publish(PointStamped())                    # empty waypoint: stop
            self.get_logger().info(f"search finished: {len(self.core.reports)} vents reported in "
                                   f"{self.core.dist:.0f} m")
            self.publish_map()

    def publish_reports(self, stamp):
        pa = PoseArray()
        pa.header.stamp = stamp
        pa.header.frame_id = FRAME_MAP
        arr = MarkerArray()
        for i, (x, y, _) in enumerate(self.core.reports):
            ps = Pose()
            ps.position.x, ps.position.y = float(x), float(y)
            ps.orientation.w = 1.0
            pa.poses.append(ps)
            m = Marker()
            m.header = pa.header
            m.ns, m.id = "reported_vents", i
            m.type, m.action = Marker.SPHERE, Marker.ADD
            m.pose.position.x, m.pose.position.y, m.pose.position.z = float(x), float(y), 2.0
            m.pose.orientation.w = 1.0
            m.scale.x = m.scale.y = m.scale.z = 10.0       # larger than life so it shows at bay scale
            m.color.r, m.color.g, m.color.b, m.color.a = 0.1, 0.8, 0.3, 1.0
            arr.markers.append(m)
        self.pub_reports.publish(pa)
        self.pub_markers.publish(arr)

    def publish_map(self):
        f, g = self.field, self.core.grid
        m = OccupancyGrid()
        m.header.stamp = self.get_clock().now().to_msg()
        m.header.frame_id = FRAME_MAP
        m.info.resolution = float(f.cell)
        m.info.height, m.info.width = int(f.shape[0]), int(f.shape[1])
        m.info.origin.position.x, m.info.origin.position.y = float(f.x0), float(f.y0)
        m.info.origin.orientation.w = 1.0
        m.data = np.clip(np.round(g.p * 100), 0, 100).astype(np.int8).ravel().tolist()
        self.pub_map.publish(m)


def main(args=None):
    rclpy.init(args=args)
    node = SearchNode()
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
