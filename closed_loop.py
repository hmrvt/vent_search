"""
closed_loop.py: the ROS 2 node graph, without ROS.

Wires the same cores the ROS nodes use (VehicleSim, NavCore, HeadingController,
SearchCore) together in one loop at a fixed time step, so the whole system can
be tested offline and compared with the synchronous study (mission.py).

  python closed_loop.py 200 205        seeds 200-204, full 15 km dives
  python closed_loop.py 200 201 3000   one short dive

Data flow (the same as the ROS topics):
  sim --gyro/compass/dvl/gps--> nav --pose--> search --waypoint--> controller --cmd--> sim
  sim --tracer, current--> search          nav --surface request--> sim
"""
import sys
import time
import numpy as np

from ventsearch.field import Field
from ventsearch.vehicle import VehicleSim, HeadingController
from ventsearch.ekf import NavCore
from ventsearch.search import SearchCore
from ventsearch.mission import score, RADII


def drone_prior_weights(field):
    from ventsearch.field import habitat
    mats, grass = habitat(field)
    if mats is None:
        return None
    w = 1.0 + 7.0 * np.sqrt(mats)
    w[grass] *= 0.2
    return w


def run(seed, budget_m=15000.0, dt=0.5, gps_every_m=1000.0, field=None, prior=True, verbose=False):
    f = field or Field()
    sim = VehicleSim(f, seed)
    x0, y0, h0 = sim.initial_fix()
    nav = NavCore(x0, y0, h0, gps_every_m=gps_every_m)
    ctl = HeadingController()
    core = SearchCore(f, prior=drone_prior_weights(f) if prior else None, budget_m=budget_m)
    speed, rate = 0.0, 0.0
    nav_err = []
    while not core.done and sim.t < 4 * budget_m:
        out = sim.step(dt, speed, rate)
        # nav node
        nav.on_imu(out["gyro"], out["speed"], dt)
        if out["dvl"] is not None:
            nav.on_dvl(out["dvl"], out["speed"])
        nav.on_compass(out["compass"])
        if out["gps"] is not None:
            nav.on_gps(*out["gps"])
        if nav.wants_surface():
            sim.request_surface()
        pose = nav.ekf.pose
        nav_err.append(np.hypot(pose[0] - out["truth"][0], pose[1] - out["truth"][1]))
        # search node
        core.on_current(out["current_heading"])
        if out["tracer"] is not None:
            core.on_tracer(out["tracer"])
        wp = None if sim.surfaced else core.on_pose(pose[0], pose[1])
        if sim.surfaced:
            wp = core.waypoint
        # controller node
        speed, rate = ctl.command(pose, wp)
    vents = f.vents[["x", "y"]].to_numpy()
    res = dict(seed=seed, sim_time_s=sim.t, distance_m=sim.distance, reports=len(core.reports),
               nav_error_mean_m=float(np.mean(nav_err)))
    for R in RADII:
        found, dup, fa, first = score(core.reports, vents, R)
        res.update({f"found_{R}": found, f"false_{R}": fa})
    errs = [np.hypot(vents[:, 0] - x, vents[:, 1] - y).min() for x, y, _ in core.reports]
    res["median_error_m"] = float(np.median(errs)) if errs else np.nan
    return res


if __name__ == "__main__":
    a = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    b = int(sys.argv[2]) if len(sys.argv) > 2 else a + 1
    budget = float(sys.argv[3]) if len(sys.argv) > 3 else 15000.0
    f = Field()
    for s in range(a, b):
        t = time.time()
        r = run(s, budget, field=f)
        print({k: (round(v, 1) if isinstance(v, float) else v) for k, v in r.items()},
              f"{time.time() - t:.0f} s wall", flush=True)
