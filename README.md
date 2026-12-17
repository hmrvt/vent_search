# vent_search: an AUV that hunts for hydrothermal vents on its own

A simulated autonomous underwater vehicle searches Paleochori Bay (Milos,
Greece), a shallow-water hydrothermal field, for vents it cannot see. It
carries a noisy chemical sensor, navigates by dead reckoning that drifts, and
does not know exactly which way the current is carrying the vent plumes. It
keeps a probability map of where vents are, updates it after every reading,
and decides where to go next by asking which move would teach it the most.

The question: **how much faster does an adaptive search find vents than a
standard pre-planned "lawnmower" survey, and at what cost in false reports?**

## About this project

This is a self-directed learning project by Hannah Roberts, a marine
geochemist who studied shallow-water hydrothermal systems, including
Paleochori Bay, for her PhD. It was built with substantial AI coding
assistance, as a way to learn AUV search, navigation and ROS 2 hands-on.
It is not expert robotics work, and **all results are from simulation**: no
vehicle was deployed, and the sensors, plumes and vents are modelled.

## Why this is a hard problem

* **The signal is downstream of the source.** A vent shows up as a plume
  drifting with the current, so a detection says "a vent is somewhere
  upstream", not "a vent is here".
* **The current wanders.** In shallow bays the plume direction changes over
  minutes. During field work at Panarea it was not possible to tell where the
  current was taking the plume, so a single water sample could be inside or
  outside it by chance. Adaptive search is designed for exactly this.
* **Plumes are patchy.** Turbulence makes the signal come in puffs, so the
  vehicle can sit in a plume and read nothing.
* **The vehicle is not sure where it is.** Position error grows with distance
  travelled until it surfaces for a GPS fix, and the velocity sensor (DVL)
  loses the seabed in the bubble streams over vents, exactly where precise
  positions matter most.

## The pieces

```
vent_search/
  ventsearch/        the core, shared by the study scripts and the ROS 2 nodes
  data/              public data (temperature points, habitat shapefiles; CC-BY 4.0)
  compare.py  tuning.py  nav_study.py  closed_loop.py     study scripts
  results/  figures/
  ros2_ws/           ROS 2 package (see ros2_ws/README.md)
```

| module (`ventsearch/`) | what it does |
|---|---|
| `field.py` | Ground truth from public data: water depth and sediment temperature over the bay from 140 diver measurements (Pichler et al. 2020); vents = points ≥ 90 °C at 10 cm, merged within 20 m (14 vents). Bacterial mats and sea grass from drone-imagery shapefiles (Khimasia et al. 2020). |
| `plume.py` | The true plume (each vent with its own strength, wandering current, puffs, sensor noise, weak signal from warm sediment) and the vehicle's simpler model of it (a range of vent strengths, current as measured). |
| `belief.py` | Occupancy-grid map, P(vent) per 10 m cell, Bayesian update from detect / no-detect readings (mean-field approximation, after Jakuba & Yoerger 2008). Expected information gain of a reading. |
| `planners.py` | Lawnmower (50 m lines) and information-gain planner (16 headings × 2 leg lengths, best bits per metre), with an optional close-up box over likely vents. |
| `pinpoint.py` | Close-up stage: fits source position and strength to the reading values over the box. |
| `nav.py` | Vehicle and navigation sensors at 1 s ticks (gyro, compass with deviation, DVL that drops out in vent bubbles, GPS when surfacing); dead reckoning or an extended Kalman filter. |
| `mission.py` | One dive, synchronous: plan, drive, read, update, report vents; scored against the truth at 5, 10, 15 and 25 m. |
| `ekf.py`, `vehicle.py`, `search.py` | The same filter, vehicle/sensor simulator and search logic as event-driven classes, for the ROS 2 nodes. |

| script | what it does |
|---|---|
| `compare.py` | Monte Carlo over random currents and noise; summary table and figures. |
| `tuning.py` | Ablation: which modelling choices improve the adaptive search (on separate seeds). |
| `nav_study.py` | Navigation alone (error vs distance) and the full search vs surfacing interval, dead reckoning vs EKF. |
| `closed_loop.py` | The ROS 2 node graph without ROS: the event-driven cores wired together at a fixed time step. |

## Four set-ups compared

1. **lawnmower**: the standard survey (50 m lines); reports a vent when a map
   cell reaches P ≥ 0.9.
2. **adaptive**: information-gain planner, same reporting rule.
3. **adaptive+closeup**: when a spot reaches P ≥ 0.8 the vehicle flies a
   30 × 30 m box of cross-current lines over it, fits the plume model to the
   reading values, and reports the fitted position (nested search, as used
   with the ABE AUV; German et al. 2008).
4. **adaptive+closeup+prior**: the map starts from the drone imagery (mats
   raise the prior up to ×8, sea grass lowers it ×5).

Each set-up uses the same sensor, navigation and map update. The drone layers
are independent of the temperature data that places the true vents, so the
prior is a fair one.

## Scoring: how close is "found"?

A report counts as finding a vent if it is **within 10 m** of it. Half the
vents are only 29–48 m from their nearest neighbour, so a looser radius (an
earlier version used 25 m) credits reports halfway between two vents, and a
diver following up in a few metres of visibility needs better than that.
Much tighter is not fair either: the "true" positions are diver GPS points,
with hot spots within 20 m merged, so they are uncertain by several metres
themselves. Scores at 5, 15 and 25 m are in the csv files, and fig. 3 shows
the whole error distribution.

## Run it

```
pip install numpy pandas matplotlib pyshp
python -m ventsearch.field    # check the bay, vents, habitat layers
python tuning.py all          # ablation on tuning seeds 0-9
python tuning.py report
python nav_study.py A        # navigation alone
python nav_study.py B all    # search vs surfacing interval (seeds 100-109)
python nav_study.py report
python compare.py 200 210     # reporting seeds (a few minutes)
python compare.py 210 220     # (can run in parallel)
python compare.py report      # results/summary.csv, figures/
python closed_loop.py 300 310 # the event-driven (ROS) version, offline
```

## Results

20 simulated dives per set-up, 15 km each, 14 vents, on seeds 200-219 (not the
seeds used for tuning or for the navigation study), EKF navigation with a GPS
fix every 1 km (`results/summary.csv`). Found / false = reports within / more
than 10 m from a true vent.

| set-up | first vent (median) | vents found | false reports | precision | median report error |
|---|---|---|---|---|---|
| lawnmower | 9.7 km (10 dives found none) | 0.9 | 1.2 | 43% | 13 m |
| adaptive | 1.6 km | 8.1 | 7.9 | 51% | 10 m |
| adaptive + close-up | 1.2 km | 8.4 | 1.4 | 86% | 5.6 m |
| adaptive + close-up + drone prior | 1.2 km | 8.7 | 1.6 | 85% | 5.0 m |

**Reproducibility.** Each dive is a long chain of decisions, so very small
floating-point differences between computers or library versions can change
which legs the vehicle flies and, with them, the outcome of a single dive.
The table was produced with Python 3.13 and NumPy 2.5. Re-running the same 20
dives of "adaptive + close-up" with Python 3.10 and NumPy 2.2 gave 7.35 vents
found within 10 m and 82% precision, against 8.4 and 86% above. Treat
differences of about one vent per dive as within the noise of this
simulation.

![example dives](figures/fig1_example_dives.png)
![performance](figures/fig2_performance.png)
![report accuracy](figures/fig3_report_accuracy.png)

**What it says**

* **Adaptive search finds the vents; the close-up stage pins them down.**
  The adaptive planner finds far more vents than the lawnmower in the same
  distance, because after a detection the most informative legs are the ones
  around and upstream of it, so it keeps sampling there. But on its own half
  its reports are more than 10 m off. Fitting the plume model to the reading
  values over a close-up box halves the typical error (10 → 5–6 m) and cuts
  false reports from about 8 to 1.5 per dive.
* **The close-up costs distance.** Each box is ~250 m, so counting anything
  within 25 m the close-up version finds fewer vents in 15 km (9.5 vs 12.0).
  It is a choice between more approximate positions and fewer precise ones;
  for sending a diver or a camera, precise wins.
* The drone-imagery prior adds a little (0.3 vents per dive here; 1.5 in an
  earlier run with simpler navigation, so treat it as small and uncertain).
* The lawnmower crosses most plumes (orange dots) but one pass rarely makes
  the map confident enough to report, and at 50 m spacing it needs ~21 km to
  cover the box, so in 15 km it never reaches the northern vents.

## Navigation: does a Kalman filter help? (`nav.py`, `nav_study.py`)

The vehicle runs at 1 s ticks with the sensors a small AUV carries: a MEMS
gyro (bias ~10°/h), a magnetic compass (2° noise and a ~2° deviation from the
vehicle's own magnetism and local anomalies; Milos is volcanic), a DVL
(velocity over the seabed, ~1 cm/s noise) and GPS when it surfaces (3 m; each
surfacing costs 40 m of the budget for the ascent, the fix and the descent).
The DVL loses bottom lock in the bubble streams over vents, up to 70% of
the time right over one.

Two ways to turn these into a position:

* **Dead reckoning**: compass heading plus DVL velocity, integrated; a GPS fix
  resets the position. During DVL dropouts it uses its speed through the
  water and knows nothing about the current.
* **Extended Kalman filter** on seven states: position, heading, gyro bias,
  compass deviation and the current (east and north). The gyro and the
  speed through the water drive the prediction; DVL, compass and GPS correct
  it. The DVL velocity minus the speed through the water reveals the
  current, so the filter keeps navigating sensibly through dropouts; and GPS
  fixes show where the vehicle really went, so it learns the compass
  deviation and gyro bias.

![navigation](figures/fig4_navigation.png)
![surfacing](figures/fig5_surfacing.png)

Full search, adaptive + close-up + drone prior, 10 dives per point (seeds 100-109):

| GPS fix every | 0.5 km | 1 km | 2 km | 4 km | never |
|---|---|---|---|---|---|
| dead reckoning: mean nav error | 5.6 m | 7.2 m | 9.4 m | 17 m | 49 m |
| EKF: mean nav error | 3.8 m | 4.5 m | 6.8 m | 10 m | 27 m |
| dead reckoning: vents found / false (10 m) | 7.9 / 2.5 | 5.9 / 4.4 | 4.6 / 5.9 | 3.4 / 8.6 | 0.2 / 10 |
| EKF: vents found / false (10 m) | 8.0 / 1.3 | 8.0 / 2.0 | 7.2 / 2.4 | 4.9 / 6.0 | 1.5 / 7.6 |

Perfect navigation (an upper bound): 10.6 found, 0.8 false, 2 m median error.

* **Before the first GPS fix the two are the same** (fig. 4): nothing yet
  tells the filter the compass is off. After it, the EKF's error stays around
  5 m between fixes, dead reckoning's climbs to 15–20 m.
* **The EKF knows how uncertain it is**: its own 1-sigma estimate tracks the
  real error (dashed line, fig. 4). That number could feed straight into the
  map (wider plume kernels when the position is uncertain) or into the
  decision of when to surface.
* **The filter is worth about one GPS interval.** EKF with a fix every 2 km
  does about as well as dead reckoning every 0.5 km, so it buys longer
  submerged legs (fewer surfacings near boats and swimmers in a busy bay).
* **Surfacing every 1 km is the chosen default**: 0.5 km is only slightly
  better and doubles the surfacings. With no GPS at all, neither method
  works: compass deviation is unobservable without an outside position.
* **Navigation still costs about two vents per dive** against perfect
  navigation. Next steps: a USBL or acoustic beacon in the bay (position
  fixes without surfacing), and terrain or vent-based navigation (a vent
  already found is a landmark).

## ROS 2 (`ros2_ws/`)

![ROS 2 simulation in RViz](media/ros_sim.gif)

*A 3 km dive in RViz (2× speed; full video: [`media/ros_sim.mp4`](media/ros_sim.mp4)).
Grey shading: water depth (light = shallow, toward the shore). Blue squares:
the vehicle's vent-probability map filling in. Lines: true and estimated
(EKF) tracks; the dense loops are close-up boxes over likely vents.*

The search also runs as four ROS 2 (Jazzy) nodes that talk only through
standard messages: a vehicle and sensor simulator that owns the simulation
clock, the EKF (`nav_msgs/Odometry` with covariance, TF), the search
(`nav_msgs/OccupancyGrid` probability map, waypoints, vent reports), and a
heading controller. RViz shows the map filling in, the true and estimated
tracks and the reported vents. It runs in the browser with GitHub
Codespaces (the repository includes a dev container), or locally under WSL2;
instructions are in [`ros2_ws/README.md`](ros2_ws/README.md).

Checks that the split into nodes did not change the behaviour:

* `closed_loop.py` wires the same event-driven cores together without ROS. On
  10 dives (seeds 300-309) it finds 9.0 vents within 10 m with 2.0 false
  reports and a 5.6 m median error, in line with the synchronous study
  (8.7 / 1.6 / 5.0).
* `ros2_ws/tools/fake_rclpy_smoke.py` runs the four actual node files in one
  process on a stand-in for `rclpy`. A full 15 km dive (seed 200): 9 of 14 vents
  found within 10 m, 1 false report, 4 m navigation error at the end. It
  caught a time-stamp rounding bug that made the EKF skip a gyro update once
  a second (now a unit test).

## Tuning: what mattered (`tuning.py`, seeds 0-9, adaptive planner, 10 m scoring)

(Run with the earlier, simpler navigation model: a constant heading bias and
GPS every 2 km. The relative effects are what matter here.)

| configuration | found | false | precision | median error |
|---|---|---|---|---|
| original (all vents assumed alike) | 7.9 | 15.2 | 34% | 19 m |
| + allow a spread of vent strengths | 8.3 | 8.5 | 49% | 11 m |
| + reported vents explain later detections | 7.4 | 13.0 | 36% | 13 m |
| both | 8.2 | 7.8 | 51% | 10 m |
| both + close-up, inspect from P 0.4 | 6.9 | 1.4 | 83% | 5.4 m |
| both + close-up, inspect from P 0.6 | 9.3 | 1.4 | 87% | 5.3 m |
| **both + close-up, inspect from P 0.8 (default)** | **9.5** | **1.4** | **87%** | **4.5 m** |
| close-up, perfect navigation | 8.3 | 1.6 | 84% | 3.0 m |
| close-up, never surfacing for GPS | 8.6 | 1.6 | 84% | 4.0 m |

* **The vehicle's plume model mattered most for the map.** Assuming every
  vent had the same strength made a strong vent's plume, detected far
  downstream, look like a weak vent close by, so reports landed tens of
  metres off. Allowing for unknown strengths halved the false reports.
* **Precise positions need the reading values, not just detect /
  no-detect.** The map works on 10 m cells and binary detections; the
  close-up fit uses how strong each reading was. In isolation (one vent, no
  neighbours) the fit is accurate to ~3 m; neighbouring vents are the main
  remaining error, partly handled by subtracting the plumes of vents already
  reported and by flying a second box when the fit lands near the box edge.
* **Inspecting too early wastes distance** (P 0.4 flies boxes over spots
  that turn out empty).
* **Navigation matters at this precision.** With perfect navigation the
  median error drops from ~4.5 to 3 m, which is what led to the navigation
  study above.

## Limitations (and next steps)

* 2D, near-bottom plume; no buoyant rise, no bubbles reaching the surface.
  At 2–20 m depth that is a fair first approximation; a 3D version is a
  natural extension.
* The vents are where divers measured, not a complete census.
* The map update uses the estimated position as if it were exact; feeding the
  EKF's uncertainty into the map is a natural next step.
* Tracer units are arbitrary. The threshold relative to the noise is what
  matters; read the signal as an ORP (redox), CO2 or temperature anomaly.
* The mean-field map update only partly handles one vent explaining several
  detections (reported vents become known sources); a particle filter over
  vent positions is the full alternative.
* The navigation model is 2D at a fixed altitude; depth, pitch and roll are
  not modelled, and the DVL dropout model (bubbles over vents only) is a
  guess. Speed-through-water error and current are partly confounded in the
  filter.
* The close-up fit assumes one source per box; a two-source fit would help
  where vents are closer than ~30 m.

## Data and credits

The two PANGAEA data sets are included in `data/` under their CC-BY 4.0
licence; please cite them as below.

* Pichler, T., Rovere, A., Khimasia, A. (2020): Temperature measurements of
  samples from the Paleochori Bay, Milos, Greece. PANGAEA,
  https://doi.org/10.1594/PANGAEA.915878 (CC-BY 4.0).
* Khimasia, A., Rovere, A., Pichler, T. (2020): Hydrothermal areas, microbial
  mats and sea grass in Paleochori Bay, Milos, Greece. Journal of Maps 16(2),
  348–356. Data: https://doi.org/10.1594/PANGAEA.915881
* Jakuba, M., Yoerger, D. (2008): Autonomous search for hydrothermal vent
  fields with occupancy grid maps. Proc. ACRA.
* Jakuba, M. (2007): Stochastic mapping for chemical plume source
  localization with application to autonomous hydrothermal vent discovery.
  PhD thesis, MIT/WHOI.
* German, C. R., Yoerger, D. R., Jakuba, M., Shank, T. M., Langmuir, C. H.,
  Nakamura, K. (2008): Hydrothermal exploration with the Autonomous Benthic
  Explorer. Deep-Sea Research I 55, 203–219.
* Saigol, Z. et al. (2009): Information-lookahead planning for AUV mapping.
  Proc. IJCAI (an information-gain planner on the same kind of map).
* Cieślak, P. (2019): Stonefish: an advanced open-source simulation tool
  designed for marine robotics, with a ROS interface. OCEANS 2019, Marseille
  (a possible drop-in physics simulator for `sim_node`).
* Leifer, I., Patro, R. K. (2002): The bubble mechanism for methane transport
  from the shallow sea bed to the surface. Continental Shelf Research 22.
