"""Unit tests that need only a sourced ROS 2 environment (run: colcon test --packages-select vent_search_ros)."""
import math

from vent_search_ros.common import stamp, to_sec, yaw_to_quat, quat_to_yaw, Geo


def test_stamp_never_goes_backwards():
    # float time just below a whole second must not round down to the previous second
    t_prev = None
    t = 0.0
    for _ in range(5000):
        t += 0.2
        s = to_sec(stamp(t))
        assert abs(s - t) < 1e-6
        if t_prev is not None:
            assert s > t_prev
        t_prev = s


def test_yaw_roundtrip():
    class Q:
        pass
    for yaw in [-3.0, -1.0, 0.0, 0.5, 2.9]:
        q = Q()
        q.x, q.y, q.z, q.w = yaw_to_quat(yaw)
        assert math.isclose(quat_to_yaw(q), yaw, abs_tol=1e-9)


def test_geo_roundtrip():
    g = Geo()
    lat, lon = g.to_latlon(500.0, 250.0)
    x, y = g.to_xy(lat, lon)
    assert abs(x - 500.0) < 1e-6 and abs(y - 250.0) < 1e-6
