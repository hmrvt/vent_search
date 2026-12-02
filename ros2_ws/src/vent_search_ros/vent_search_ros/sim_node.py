"""
sim_node: the world. Vehicle dynamics, bottom current, vent plumes and every
sensor, with their errors (ventsearch.vehicle.VehicleSim). It also owns the
simulation clock: it publishes /clock, running time_scale x faster than real
time, and every other node runs on that clock (use_sim_time).

Publishes
  /clock                    rosgraph_msgs/Clock
  /imu                      sensor_msgs/Imu          yaw rate (gyro), no orientation
  /compass/heading          std_msgs/Float64         heading, rad, ENU (0 = east)
  /dvl                      geometry_msgs/TwistWithCovarianceStamped  velocity over the seabed,
                                                     vehicle frame; not published without bottom lock
  /water_speed              std_msgs/Float64         speed through the water (from thrust), m/s
  /gps/fix                  sensor_msgs/NavSatFix    only at the surface
  /surfaced                 std_msgs/Bool
  /tracer                   std_msgs/Float64         chemical sensor (tracer units)
  /current/heading          std_msgs/Float64         measured direction the current flows toward, rad
  /truth/odom, /truth/path  ground truth for display and scoring
  /truth/vents              visualization_msgs/MarkerArray (latched)
  /bathymetry               nav_msgs/OccupancyGrid (latched): water depth, 0 = shore-shallow, 100 = 20 m
  /bay_labels               visualization_msgs/MarkerArray (latched): "shore", "open sea", north arrow
  /truth/score              std_msgs/String          live score of /vent_reports against the truth
Subscribes
  /cmd_vel                  geometry_msgs/Twist      linear.x speed (m/s), angular.z yaw rate (rad/s)
  /surface_request          std_msgs/Empty
  /vent_reports             geometry_msgs/PoseArray  (for scoring only)
"""
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy
from rclpy.parameter import Parameter

from rosgraph_msgs.msg import Clock
from std_msgs.msg import Float64, Bool, Empty, String
from geometry_msgs.msg import Twist, TwistWithCovarianceStamped, PoseArray, PoseStamped
from sensor_msgs.msg import Imu, NavSatFix, NavSatStatus
from nav_msgs.msg import Odometry, Path, OccupancyGrid
from visualization_msgs.msg import Marker, MarkerArray

from ventsearch.field import Field
from ventsearch.vehicle import VehicleSim
from ventsearch.mission import score

from .common import declare, stamp, yaw_to_quat, Geo, FRAME_MAP, FRAME_TRUTH

LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)


class SimNode(Node):
    def __init__(self):
        super().__init__("sim_node")
        # This node IS the clock, so it must run on wall time.
        self.set_parameters([Parameter("use_sim_time", Parameter.Type.BOOL, False)])
        declare(self, "seed", 200)
        declare(self, "dt", 0.2)                 # simulation step, s
        declare(self, "time_scale", 20.0)        # x real time
        declare(self, "gps_sd", 3.0)
        declare(self, "compass_dev_deg", 2.0)
        declare(self, "gyro_bias_dph", 10.0)
        declare(self, "current_ms", 0.08)
        p = lambda n: self.get_parameter(n).value

        self.field = Field()
        self.geo = Geo()
        self.sim = VehicleSim(self.field, int(p("seed")), gps_sd=p("gps_sd"),
                              compass_dev_deg=p("compass_dev_deg"),
                              gyro_bias_dph=p("gyro_bias_dph"), current_ms=p("current_ms"))
        self.dt = float(p("dt"))
        self.cmd = (0.0, 0.0)

        pub = self.create_publisher
        self.pub_clock = pub(Clock, "/clock", 10)
        self.pub_imu = pub(Imu, "/imu", 50)
        self.pub_compass = pub(Float64, "/compass/heading", 50)
        self.pub_dvl = pub(TwistWithCovarianceStamped, "/dvl", 50)
        self.pub_speed = pub(Float64, "/water_speed", 50)
        self.pub_gps = pub(NavSatFix, "/gps/fix", 10)
        self.pub_surfaced = pub(Bool, "/surfaced", 10)
        self.pub_tracer = pub(Float64, "/tracer", 50)
        self.pub_current = pub(Float64, "/current/heading", 50)
        self.pub_truth = pub(Odometry, "/truth/odom", 10)
        self.pub_truth_path = pub(Path, "/truth/path", 1)
        self.pub_vents = pub(MarkerArray, "/truth/vents", LATCHED)
        self.pub_score = pub(String, "/truth/score", 10)
        self.pub_bathy = pub(OccupancyGrid, "/bathymetry", LATCHED)
        self.pub_labels = pub(MarkerArray, "/bay_labels", LATCHED)

        self.create_subscription(Twist, "/cmd_vel", self.on_cmd, 10)
        self.create_subscription(Empty, "/surface_request", self.on_surface, 10)
        self.create_subscription(PoseArray, "/vent_reports", self.on_reports, 10)

        self.path = Path()
        self.path.header.frame_id = FRAME_MAP
        self.last_path_xy = None
        self.publish_vents()
        self.publish_bay()
        self.initial_fix_sent = 0
        self.create_timer(self.dt / float(p("time_scale")), self.tick)
        self.get_logger().info(
            f"Paleochori Bay: {len(self.field.vents)} vents, seed {p('seed')}, "
            f"{p('time_scale'):.0f}x real time")

    # ---------------------------------------------------------------- inputs
    def on_cmd(self, msg):
        self.cmd = (msg.linear.x, msg.angular.z)

    def on_surface(self, _msg):
        if not self.sim.surfaced:
            self.get_logger().info(f"surfacing for a GPS fix ({self.sim.distance:.0f} m travelled)")
        self.sim.request_surface()

    def on_reports(self, msg):
        vents = self.field.vents[["x", "y"]].to_numpy()
        reps = [(p.position.x, p.position.y, 0.0) for p in msg.poses]
        f10, _, fa10, _ = score(reps, vents, 10)
        txt = f"{len(reps)} reports: {f10} of {len(vents)} vents found within 10 m, {fa10} more than 10 m off"
        self.pub_score.publish(String(data=txt))
        self.get_logger().info(txt)

    # ------------------------------------------------------------------ loop
    def tick(self):
        t0 = self.sim.t
        if self.initial_fix_sent < 5:
            # a few launch fixes so the navigation filter can initialise
            x, y, h = self.sim.initial_fix()
            self.publish_fix(x, y, t0)
            self.pub_compass.publish(Float64(data=h))
            self.initial_fix_sent += 1
        out = self.sim.step(self.dt, *self.cmd)
        t = out["t"]
        self.pub_clock.publish(Clock(clock=stamp(t)))

        imu = Imu()
        imu.header.stamp = stamp(t)
        imu.header.frame_id = "base_link"
        imu.orientation_covariance = [-1.0] + [0.0] * 8         # no orientation provided
        imu.angular_velocity.z = out["gyro"]
        self.pub_imu.publish(imu)
        self.pub_compass.publish(Float64(data=out["compass"]))
        self.pub_speed.publish(Float64(data=out["speed"]))
        self.pub_current.publish(Float64(data=out["current_heading"]))
        self.pub_surfaced.publish(Bool(data=self.sim.surfaced))
        if out["dvl"] is not None:
            m = TwistWithCovarianceStamped()
            m.header.stamp = stamp(t)
            m.header.frame_id = "base_link"
            m.twist.twist.linear.x, m.twist.twist.linear.y = out["dvl"]
            cov = [0.0] * 36
            cov[0] = cov[7] = 0.01 ** 2
            m.twist.covariance = cov
            self.pub_dvl.publish(m)
        if out["tracer"] is not None:
            self.pub_tracer.publish(Float64(data=out["tracer"]))
        if out["gps"] is not None:
            self.publish_fix(*out["gps"], t)
        self.publish_truth(*out["truth"], t)

    # --------------------------------------------------------------- outputs
    def publish_fix(self, x, y, t):
        lat, lon = self.geo.to_latlon(x, y)
        m = NavSatFix()
        m.header.stamp = stamp(t)
        m.header.frame_id = "gps"
        m.status.status = NavSatStatus.STATUS_FIX
        m.status.service = NavSatStatus.SERVICE_GPS
        m.latitude, m.longitude, m.altitude = lat, lon, 0.0
        sd2 = float(self.get_parameter("gps_sd").value) ** 2
        m.position_covariance = [sd2, 0.0, 0.0, 0.0, sd2, 0.0, 0.0, 0.0, 4 * sd2]
        m.position_covariance_type = NavSatFix.COVARIANCE_TYPE_DIAGONAL_KNOWN
        self.pub_gps.publish(m)

    def publish_truth(self, x, y, psi, t):
        o = Odometry()
        o.header.stamp = stamp(t)
        o.header.frame_id = FRAME_MAP
        o.child_frame_id = FRAME_TRUTH
        o.pose.pose.position.x, o.pose.pose.position.y = x, y
        q = yaw_to_quat(psi)
        o.pose.pose.orientation.x, o.pose.pose.orientation.y, o.pose.pose.orientation.z, o.pose.pose.orientation.w = q
        self.pub_truth.publish(o)
        if self.last_path_xy is None or np.hypot(x - self.last_path_xy[0], y - self.last_path_xy[1]) > 5.0:
            ps = PoseStamped()
            ps.header = o.header
            ps.pose = o.pose.pose
            self.path.poses.append(ps)
            self.path.header.stamp = o.header.stamp
            if len(self.path.poses) % 10 == 0:                 # every 50 m: a 15 km path is long
                self.pub_truth_path.publish(self.path)
            self.last_path_xy = (x, y)

    def publish_vents(self):
        arr = MarkerArray()
        for i, v in enumerate(self.field.vents.itertuples()):
            m = Marker()
            m.header.frame_id = FRAME_MAP
            m.ns, m.id = "true_vents", i
            m.type, m.action = Marker.CYLINDER, Marker.ADD
            m.pose.position.x, m.pose.position.y, m.pose.position.z = float(v.x), float(v.y), 1.0
            m.pose.orientation.w = 1.0
            m.scale.x = m.scale.y = 14.0                     # drawn larger than life so it shows at bay scale
            m.scale.z = 0.5
            m.color.r, m.color.g, m.color.b, m.color.a = 0.05, 0.05, 0.05, 0.9
            arr.markers.append(m)
        self.pub_vents.publish(arr)


    def publish_bay(self):
        """Seabed depth as a background layer, plus labels, so the bay is readable in RViz.
        Depth is interpolated from the 140 diver measurements (ventsearch.field)."""
        f = self.field
        m = OccupancyGrid()
        m.header.frame_id = FRAME_MAP
        m.info.resolution = float(f.cell)
        m.info.height, m.info.width = int(f.shape[0]), int(f.shape[1])
        m.info.origin.position.x, m.info.origin.position.y = float(f.x0), float(f.y0)
        m.info.origin.position.z = -0.2                      # under the probability map
        m.info.origin.orientation.w = 1.0
        m.data = np.clip(np.round(f.depth / 20.0 * 100), 0, 100).astype(np.int8).ravel().tolist()
        self.pub_bathy.publish(m)

        arr = MarkerArray()
        cx = float((f.x0 + f.x1) / 2)

        def text(i, x, y, txt, size=25.0):
            t = Marker()
            t.header.frame_id = FRAME_MAP
            t.ns, t.id = "bay_labels", i
            t.type, t.action = Marker.TEXT_VIEW_FACING, Marker.ADD
            t.pose.position.x, t.pose.position.y, t.pose.position.z = x, y, 5.0
            t.pose.orientation.w = 1.0
            t.scale.z = size
            t.color.r = t.color.g = t.color.b = 0.25
            t.color.a = 1.0
            t.text = txt
            return t

        # RViz's text font drops spaces, so labels are single words (one per line)
        arr.markers.append(text(0, cx, float(f.y1) + 40, "SHORE\n(north)"))
        arr.markers.append(text(1, cx, float(f.y0) - 45, "SEA\n(south)"))
        arr.markers.append(text(2, float(f.x0) + 20, float(f.y0) - 30, "start", 18.0))
        arrow = Marker()
        arrow.header.frame_id = FRAME_MAP
        arrow.ns, arrow.id = "bay_labels", 3
        arrow.type, arrow.action = Marker.ARROW, Marker.ADD
        arrow.pose.position.x, arrow.pose.position.y = float(f.x1) + 40, float(f.y1) - 120
        q = yaw_to_quat(np.pi / 2)                           # pointing north
        arrow.pose.orientation.x, arrow.pose.orientation.y, arrow.pose.orientation.z, arrow.pose.orientation.w = q
        arrow.scale.x, arrow.scale.y, arrow.scale.z = 80.0, 8.0, 8.0
        arrow.color.r = arrow.color.g = arrow.color.b = 0.25
        arrow.color.a = 1.0
        arr.markers.append(arrow)
        self.pub_labels.publish(arr)


def main(args=None):
    rclpy.init(args=args)
    node = SimNode()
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
