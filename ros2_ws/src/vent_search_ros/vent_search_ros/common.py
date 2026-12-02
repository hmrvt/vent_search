"""Shared helpers: time stamps, quaternions, local metres <-> latitude/longitude."""
import math

from builtin_interfaces.msg import Time
from rcl_interfaces.msg import ParameterDescriptor

try:
    from ventsearch.field import load_points
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "Cannot import the 'ventsearch' core. Put the vent_search repository on PYTHONPATH, "
        "e.g.  export PYTHONPATH=$HOME/vent_search:$PYTHONPATH") from e

FRAME_MAP = "map"
FRAME_BASE = "base_link"
FRAME_TRUTH = "base_link_truth"


def stamp(t):
    """Seconds (float) -> builtin_interfaces/Time."""
    msg = Time()
    # round to whole nanoseconds first: int(t) on 192.99999999 would give 192 s
    msg.sec, msg.nanosec = divmod(int(round(t * 1e9)), 1_000_000_000)
    return msg


def to_sec(time_msg):
    return time_msg.sec + time_msg.nanosec * 1e-9


def yaw_to_quat(yaw):
    """(x, y, z, w) for a rotation about z."""
    return 0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0)


def quat_to_yaw(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class Geo:
    """Local x (east) / y (north) metres in the bay <-> WGS84, same origin as ventsearch.field."""

    def __init__(self):
        lat0, lon0, latm = load_points().attrs["origin"]
        self.lat0, self.lon0 = lat0, lon0
        self.kx = 111_320 * math.cos(math.radians(latm))
        self.ky = 110_540

    def to_latlon(self, x, y):
        return self.lat0 + y / self.ky, self.lon0 + x / self.kx

    def to_xy(self, lat, lon):
        return (lon - self.lon0) * self.kx, (lat - self.lat0) * self.ky


def declare(node, name, default):
    """Declare a parameter that accepts ints or floats alike (budget_m:=3000 or 3000.0)."""
    node.declare_parameter(name, default, ParameterDescriptor(dynamic_typing=True))
