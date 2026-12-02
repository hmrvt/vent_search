"""
Smoke test: run the four vent_search_ros nodes together in one process on a
tiny stand-in for rclpy (tools/fake_rclpy.py), without a ROS installation.
Publishing calls subscribers directly, and the sim node's timer is stepped in
a loop. Checks wiring and logic, not ROS itself.

  python ros2_ws/tools/fake_rclpy_smoke.py [budget_m] [seed]
"""
import sys
import time
from pathlib import Path

import yaml

TOOLS = Path(__file__).resolve().parent
REPO = TOOLS.parent.parent
PKG = REPO / "ros2_ws" / "src" / "vent_search_ros"
for p in (TOOLS, REPO, PKG):
    sys.path.insert(0, str(p))
import fake_rclpy as F  # noqa: E402  (must come before the node imports)

cfg = yaml.safe_load(open(PKG / "config" / "params.yaml"))
F.PARAMS = {k: v["ros__parameters"] for k, v in cfg.items()}
budget = float(sys.argv[1]) if len(sys.argv) > 1 else 3000
F.PARAMS["search_node"]["budget_m"] = budget
F.PARAMS["sim_node"]["seed"] = int(sys.argv[2]) if len(sys.argv) > 2 else 200

from vent_search_ros.sim_node import SimNode
from vent_search_ros.nav_node import NavNode
from vent_search_ros.search_node import SearchNode
from vent_search_ros.controller_node import ControllerNode

t0 = time.time()
sim, nav, search, ctl = SimNode(), NavNode(), SearchNode(), ControllerNode()
sim_tick = [cb for n, p, cb in F.TIMERS if n is sim][0]
map_cb = [cb for n, p, cb in F.TIMERS if n is search][0]
dt = sim.dt
i = 0
while not search.core.done and i < 200000:
    sim_tick()
    i += 1
    if i % int(10 / dt) == 0:
        map_cb()
print(f"\n{i} sim ticks ({sim.sim.t / 3600:.2f} h sim time) in {time.time() - t0:.0f} s wall")
print("messages published:", {t: p.count for node in (sim, nav, search, ctl) for t, p in node.pubs.items()})
import numpy as np
x, y, _ = nav.core.ekf.pose
print(f"final nav error {np.hypot(x - sim.sim.pos[0], y - sim.sim.pos[1]):.1f} m; "
      f"distance {sim.sim.distance:.0f} m; reports {len(search.core.reports)}")
