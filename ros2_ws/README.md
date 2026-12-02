# vent_search_ros: the vent search as ROS 2 nodes

The same search as the offline study (`../ventsearch/`), split into ROS 2
nodes that talk only through standard messages, the way it would be
structured on a real vehicle:

```
             /imu  /compass/heading  /dvl  /water_speed  /gps/fix
  sim_node ───────────────────────────────────────────────────────▶ nav_node (EKF)
     ▲  │                                                              │  /odom, TF map→base_link
     │  │ /tracer  /current/heading  /surfaced                         │  /surface_request ──▶ sim_node
     │  └──────────────────────────────────────▶ search_node ◀─────────┤
     │                                              │ /waypoint        │
     │ /cmd_vel                                     ▼                  │
     └──────────────────────────────────────── controller_node ◀───────┘
```

| node | role | main topics |
|---|---|---|
| `sim_node` | The world: vehicle dynamics, bottom current, vent plumes, sensors with their errors. Owns the simulation clock (`/clock`, default 20× real time). Scores reports against the truth. | pub `/imu`, `/compass/heading`, `/dvl`, `/water_speed`, `/gps/fix`, `/tracer`, `/current/heading`, `/surfaced`, `/truth/*`; sub `/cmd_vel`, `/surface_request` |
| `nav_node` | 7-state EKF (position, heading, gyro bias, compass deviation, current). Decides when to surface for GPS. | pub `/odom` (with covariance), TF, `/nav/path`, `/surface_request` |
| `search_node` | Probability map, information-gain planner, close-up boxes, plume fit, vent reports. | pub `/waypoint`, `/vent_map` (OccupancyGrid), `/vent_reports`, `/vent_markers`, `/search/status` |
| `controller_node` | Steers to the waypoint using the *estimated* pose. | pub `/cmd_vel` |

The vehicle never sees the truth: the search and the controller only get the
EKF's estimate, so navigation errors show up in RViz as the gap between the
grey (true) and blue (estimated) tracks.

## Run it in the browser (GitHub Codespaces, nothing to install)

The repository has a dev container (`.devcontainer/`): Ubuntu 24.04 with ROS 2
Jazzy, a small desktop for RViz shown in a browser tab, and a setup script
that builds the workspace. Your own computer only runs a browser.

1. Put `vent_search` on GitHub as its own repository (see the main README).
2. On the repository page: **Code → Codespaces → Create codespace on main**.
   The first start takes ~5-10 minutes (it downloads ROS and builds the
   package); later starts take seconds.
3. When the setup has finished, open a **new** terminal (`+` in the terminal
   panel) and run
   ```
   ros2 launch vent_search_ros vent_search.launch.py budget_m:=3000
   ```
4. Open the **Ports** tab, find port 6080 ("Desktop (RViz)") and click the
   globe icon. In the page that opens, click **Connect** (password `ros`).
   RViz is on that desktop.

The free monthly allowance for a personal account (60 hours on the default
2-core machine) is far more than this needs. Stop the codespace when you are
done (it also stops by itself after 30 minutes idle), and delete it when you
no longer need it, since stored codespaces count against the free storage.

## Install on your own machine (Windows, WSL2 + Ubuntu 24.04 + ROS 2 Jazzy)

Only if you want ROS locally; Codespaces above is easier.

ROS 2 Jazzy targets Ubuntu 24.04. On Windows the simplest route is WSL2.

1. **Ubuntu in WSL2.** In PowerShell (as administrator):
   ```
   wsl --install -d Ubuntu-24.04
   ```
   Restart if asked, then open "Ubuntu 24.04" from the Start menu and create a
   user. RViz windows open on Windows directly (WSLg, Windows 11 or recent
   Windows 10).

2. **ROS 2 Jazzy.** Follow the official guide *Ubuntu (deb packages)* for
   Jazzy: https://docs.ros.org/en/jazzy/Installation/Ubuntu-Install-Debs.html
   (locale, enable the ROS 2 apt repository, then)
   ```
   sudo apt update && sudo apt upgrade
   sudo apt install ros-jazzy-desktop ros-dev-tools
   ```

3. **Python dependencies of the core.**
   ```
   sudo apt install python3-pandas python3-matplotlib python3-pyshp
   ```

4. **Get the code into WSL** (building on the Windows drive is slow, so copy it):
   ```
   cp -r /mnt/c/Users/hanna/dev/neural/vent_search ~/vent_search
   ```

5. **Build.**
   ```
   source /opt/ros/jazzy/setup.bash
   cd ~/vent_search/ros2_ws
   colcon build --symlink-install
   source install/setup.bash
   export PYTHONPATH=$HOME/vent_search:$PYTHONPATH     # the ventsearch core
   ```
   To avoid typing the last three lines every time, add them to `~/.bashrc`:
   ```
   echo 'source /opt/ros/jazzy/setup.bash' >> ~/.bashrc
   echo 'source ~/vent_search/ros2_ws/install/setup.bash' >> ~/.bashrc
   echo 'export PYTHONPATH=$HOME/vent_search:$PYTHONPATH' >> ~/.bashrc
   ```

6. **Test.**
   ```
   colcon test --packages-select vent_search_ros && colcon test-result --verbose
   ```

## Run

```
ros2 launch vent_search_ros vent_search.launch.py
```

A 15 km dive is ~4.5 hours of simulated time, ~14 minutes at the default 20×.
For a quick look:

```
ros2 launch vent_search_ros vent_search.launch.py budget_m:=3000 time_scale:=40
```

Launch arguments: `seed` (current, sensor errors, noise), `time_scale`,
`budget_m`, `gps_every_m`, `closeup` (`true`/`false`), `rviz` (`true`/`false`).
Everything else is in `config/params.yaml`.

RViz shows the vent probability map (filling in as the vehicle learns), the
true and estimated tracks, the EKF's position uncertainty, the true vents
(dark cylinders) and the reported ones (green spheres). The terminal shows
GPS fixes, vent reports and the live score from `sim_node`
("9 of 14 vents found within 10 m, ...").

### Things to try (and to show in an interview)

```
rqt_graph                                    # the node graph
ros2 topic list
ros2 topic hz /imu                           # sensor rates
ros2 topic echo /search/status
ros2 topic echo /truth/score
ros2 bag record -o dive_200 /odom /truth/odom /tracer /vent_reports /vent_map   # record a dive
ros2 bag play dive_200                       # replay it (e.g. into RViz)
ros2 launch vent_search_ros vent_search.launch.py closeup:=false   # compare without the close-up stage
ros2 launch vent_search_ros vent_search.launch.py gps_every_m:=4000 # less surfacing: watch the tracks diverge
```

For a demo video, record the RViz window (Xbox Game Bar, `Win+Alt+R`, or OBS)
during a `time_scale:=60` run.

## Testing without ROS

`tools/fake_rclpy_smoke.py` runs all four nodes in one process on a tiny
stand-in for `rclpy` and the message types, so the node wiring can be checked
without a ROS installation (this is how the package was first tested; it
found a time-stamp rounding bug that made the EKF skip gyro updates once a
second, now covered by `test/test_common.py`):

```
python ros2_ws/tools/fake_rclpy_smoke.py 3000      # from the repo root; 3 km dive, ~5 s
```

It checks wiring and logic, not ROS itself (QoS, timing, executors); the
real test is `ros2 launch`.

## Swapping in a full simulator

`sim_node` is a lightweight stand-in so the whole system runs anywhere. Because
`nav_node`, `search_node` and `controller_node` only see standard messages,
it can be replaced by a physics simulator that publishes the same sensor
topics, for example Stonefish (`stonefish_ros2`, an underwater simulator with
hydrodynamics, DVL, IMU and GPS sensors). The plume and tracer sensor would
stay a small custom node, since no off-the-shelf simulator models
hydrothermal plumes.
