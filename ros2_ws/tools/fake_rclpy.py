"""Minimal in-process stand-in for rclpy + message packages, for smoke-testing node wiring
without a ROS installation. Publishing calls subscribers synchronously."""
import sys
import types
import time as _time

BUS = {}          # topic -> list of callbacks
TIMERS = []       # (node, period, callback)
PARAMS = {}       # node name -> {param: value}
LOG = []


class _Meta(type):
    def __getattr__(cls, name):          # message constants, e.g. Marker.SPHERE
        if name.isupper():
            return 0
        raise AttributeError(name)


LIST_FIELDS = {"poses", "markers", "covariance", "position_covariance", "orientation_covariance", "data_list"}


class Msg(metaclass=_Meta):
    def __init__(self, **kw):
        for k, v in kw.items():
            object.__setattr__(self, k, v)

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        v = [] if name in LIST_FIELDS else (0.0 if name in ("x", "y", "z", "w", "data", "sec", "nanosec",
                                                               "latitude", "longitude", "altitude",
                                                               "resolution", "width", "height") else Msg())
        if name == "frame_id":
            v = ""
        object.__setattr__(self, name, v)
        return v

    def __bool__(self):
        return True


def _msg_module(modname, names):
    m = types.ModuleType(modname)
    for n in names:
        setattr(m, n, type(n, (Msg,), {}))
    sys.modules[modname] = m
    return m


for pkg, names in {
    "std_msgs.msg": ["Float64", "Bool", "Empty", "String"],
    "geometry_msgs.msg": ["Twist", "TwistWithCovarianceStamped", "PoseArray", "PoseStamped", "Pose",
                          "PointStamped", "TransformStamped"],
    "sensor_msgs.msg": ["Imu", "NavSatFix", "NavSatStatus"],
    "nav_msgs.msg": ["Odometry", "Path", "OccupancyGrid"],
    "visualization_msgs.msg": ["Marker", "MarkerArray"],
    "rosgraph_msgs.msg": ["Clock"],
    "builtin_interfaces.msg": ["Time"],
    "rcl_interfaces.msg": ["ParameterDescriptor"],
}.items():
    sys.modules.setdefault(pkg.split(".")[0], types.ModuleType(pkg.split(".")[0]))
    _msg_module(pkg, names)


class _Pub:
    def __init__(self, topic):
        self.topic = topic
        self.count = 0

    def publish(self, msg):
        self.count += 1
        for cb in list(BUS.get(self.topic, [])):
            cb(msg)


class _Logger:
    def __init__(self, name):
        self.name = name

    def info(self, s):
        LOG.append((self.name, s))
        print(f"[{self.name}] {s}")

    warn = warning = error = info


class _Param:
    def __init__(self, v):
        self.value = v


class _Clock:
    def now(self):
        class N:
            def to_msg(self_inner):
                return sys.modules["builtin_interfaces.msg"].Time()
        return N()


class Node:
    def __init__(self, name):
        self._name = name
        self._params = {}
        self.pubs = {}

    def declare_parameter(self, name, default, descriptor=None):
        self._params[name] = PARAMS.get(self._name, {}).get(name, default)

    def get_parameter(self, name):
        return _Param(self._params[name])

    def set_parameters(self, ps):
        pass

    def create_publisher(self, typ, topic, qos):
        p = _Pub(topic)
        self.pubs[topic] = p
        return p

    def create_subscription(self, typ, topic, cb, qos):
        BUS.setdefault(topic, []).append(cb)

    def create_timer(self, period, cb):
        TIMERS.append((self, period, cb))

    def get_logger(self):
        return _Logger(self._name)

    def get_clock(self):
        return _Clock()

    def destroy_node(self):
        pass


rclpy = types.ModuleType("rclpy")
rclpy.init = lambda args=None: None
rclpy.ok = lambda: True
rclpy.shutdown = lambda: None
rclpy.spin = lambda node: None
node_mod = types.ModuleType("rclpy.node")
node_mod.Node = Node
qos = types.ModuleType("rclpy.qos")
qos.QoSProfile = lambda **kw: kw
qos.DurabilityPolicy = types.SimpleNamespace(TRANSIENT_LOCAL=1, VOLATILE=2)
param = types.ModuleType("rclpy.parameter")


class Parameter:
    class Type:
        BOOL = 1

    def __init__(self, *a):
        pass


param.Parameter = Parameter
sys.modules.update({"rclpy": rclpy, "rclpy.node": node_mod, "rclpy.qos": qos, "rclpy.parameter": param})
tf2 = types.ModuleType("tf2_ros")


class TransformBroadcaster:
    def __init__(self, node):
        self.n = 0

    def sendTransform(self, t):
        self.n += 1


tf2.TransformBroadcaster = TransformBroadcaster
sys.modules["tf2_ros"] = tf2
