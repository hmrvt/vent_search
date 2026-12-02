"""
tuning.py: what actually improves the adaptive search? (an ablation study)

Each configuration changes one thing and runs the adaptive planner on seeds
0-9 (tuning seeds; compare.py reports on seeds >= 100).

  original        the first version: vehicle assumes every vent has the same
                  strength, and keeps treating detections from vents it has
                  already reported as evidence of new ones
  +strengths      vehicle allows vent strengths of 1.5, 3 or 6 (tracer units)
  +explain_away   reported vents become known sources that explain detections
  both            both changes (the default map settings)
  closeup         both + close-up box and plume fit before reporting, inspecting from P 0.6
  closeup_p40     ... inspecting from P 0.4
  closeup_p80     ... inspecting from P 0.8 (chosen as the default)
  closeup_perfect_nav   closeup, no navigation error at all
  closeup_no_gps        closeup, never surfacing for GPS

Scored within 10 m of a true vent (25 m also kept).

  python tuning.py original     one configuration -> results/tuning_original.csv
  python tuning.py all          all, one after another
  python tuning.py report
"""
import sys
from pathlib import Path
import pandas as pd

from ventsearch import plume
from ventsearch.field import Field
from compare import make
from ventsearch.planners import InfoGain
from ventsearch.mission import run_mission

RES = Path(__file__).resolve().parent / "results"
SEEDS = range(0, 10)
CONFIGS = ["original", "+strengths", "+explain_away", "both", "closeup", "closeup_p40",
           "closeup_p80", "closeup_perfect_nav", "closeup_no_gps"]


def run(name):
    q_set, explain, kw = (1.5, 3.0, 6.0), True, {}
    if name in ("original", "+explain_away"):
        q_set = (plume.Q_NOMINAL,)
    if name in ("original", "+strengths"):
        explain = False
    if name.endswith("perfect_nav"):
        kw["nav_kw"] = dict(heading_bias_deg=0, speed_noise=0, gps_sd=0)
    if name.endswith("no_gps"):
        kw["nav_kw"] = dict(gps_every_m=0)
    plume.Q_SET = q_set
    f = Field()
    rows = []
    for s in SEEDS:
        if name.startswith("closeup"):
            p_insp = {"closeup_p40": 0.4, "closeup_p80": 0.8}.get(name, 0.6)
            planner = InfoGain(f, closeup=True, p_inspect=p_insp)
            planner.name = name
        else:
            planner = make(f, "adaptive")
        r = run_mission(f, planner, s, 15000, grid_kw=dict(explain_away=explain), **kw)
        rows.append({k: r[k] for k in ["seed", "first_10", "found_10", "false_10", "found_25",
                                       "false_25", "median_error_m", "nav_error_end_m"]})
        print(name, s, rows[-1], flush=True)
    pd.DataFrame(rows).assign(config=name).to_csv(RES / f"tuning_{name}.csv", index=False)


def report():
    d = pd.concat(pd.read_csv(RES / f"tuning_{c}.csv") for c in CONFIGS if (RES / f"tuning_{c}.csv").exists())
    g = d.groupby("config", sort=False).agg(
        first_find_m=("first_10", "median"), found_10=("found_10", "mean"),
        false_10=("false_10", "mean"), found_25=("found_25", "mean"), false_25=("false_25", "mean"),
        median_error_m=("median_error_m", "median"), nav_error_m=("nav_error_end_m", "median"))
    g.insert(3, "precision_10", g.found_10 / (g.found_10 + g.false_10))
    print(f"adaptive planner, tuning seeds {SEEDS.start}-{SEEDS.stop - 1}, 15 km, 14 vents; scored within 10 m (and 25 m)")
    print(g.round(2).to_string())
    g.round(3).to_csv(RES / "tuning_summary.csv")


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else "report"
    if arg == "report":
        report()
    elif arg == "all":
        for c in CONFIGS:
            run(c)
    else:
        run(arg)
