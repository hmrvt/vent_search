"""
ventsearch: autonomous search for hydrothermal vents, simulated in Paleochori Bay (Milos).

Core modules, shared by the offline study scripts (compare.py, tuning.py,
nav_study.py) and the ROS 2 nodes (ros2_ws/src/vent_search_ros):

  field      ground truth from public data (vents, depth, habitat layers)
  plume      true plume / sensor model, and the vehicle's model of it
  belief     occupancy-grid map of vent probability
  planners   lawnmower and information-gain planners, close-up boxes
  pinpoint   close-up plume fit
  nav        vehicle, navigation sensors, dead reckoning and EKF (offline study)
  ekf        the same EKF as a standalone class (used by the ROS nav node)
  vehicle    vehicle + sensor simulator and heading controller (used by the ROS nodes)
  search     the search "brain" as an event-driven class (used by the ROS search node)
  mission    one simulated dive, synchronous (offline study)
"""
