#!/usr/bin/env bash
# One-time setup inside the dev container: Python dependencies of the core,
# build the ROS 2 workspace, and make new terminals ready to use.
set -e
SUDO=$(command -v sudo || true)
$SUDO apt-get update
$SUDO apt-get install -y python3-pandas python3-matplotlib python3-pyshp python3-yaml

REPO=$(pwd)
source /opt/ros/jazzy/setup.bash
cd "$REPO/ros2_ws"
colcon build --symlink-install

grep -q "vent_search setup" ~/.bashrc || cat >> ~/.bashrc <<RC
# vent_search setup
source /opt/ros/jazzy/setup.bash
source $REPO/ros2_ws/install/setup.bash
export PYTHONPATH=$REPO:\$PYTHONPATH
export DISPLAY=:1
RC
echo "Setup done. Open a new terminal and run:"
echo "  ros2 launch vent_search_ros vent_search.launch.py budget_m:=3000"
