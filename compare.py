"""
compare.py: lawnmower vs adaptive search, with and without the close-up stage
and a drone-imagery prior.

Four set-ups, the same seeds (same current, same noise draws to start with):
  lawnmower                50 m line spacing, flat prior
  adaptive                 information-gain planner, flat prior
  adaptive+closeup         ... plus a close-up box and plume fit before reporting
  adaptive+closeup+prior   ... plus a prior from bacterial mats / sea grass

Scores are at 10 m (a report within 10 m of a true vent counts as finding it);
5, 15 and 25 m are in the csv files.

Every set-up uses the same sensor, navigation, belief update and declaration
rule; only the path (and the prior) differ, so differences are down to them.

Seeds 0-99 are used for tuning (tuning.py) and 100-199 for the navigation
study (nav_study.py, which chose the GPS interval); report on seeds >= 200 so
the results are not measured on the same dives the settings were chosen on.

Run in batches (each adaptive dive takes a few seconds to a minute):
  python compare.py 200 210     seeds 200-209, written to results/runs_200_210.csv
                                (batches can run in parallel in separate terminals)
  python compare.py report      summary table + figures
"""
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd

from ventsearch.field import Field, habitat
from ventsearch.planners import Lawnmower, InfoGain
from ventsearch.mission import run_mission

HERE = Path(__file__).resolve().parent
RES, FIG = HERE / "results", HERE / "figures"
RES.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)
BUDGET_M = 15000.0
SETUPS = ["lawnmower", "adaptive", "adaptive+closeup", "adaptive+closeup+prior"]


def drone_prior(field):
    """Prior weight: 1 everywhere, up to x8 where bacterial mats cover the cell,
    x0.2 under sea grass. None if the shapefiles are missing."""
    mats, grass = habitat(field)
    if mats is None:
        return None
    w = 1.0 + 7.0 * np.sqrt(mats)
    w[grass] *= 0.2
    return w


def make(field, setup):
    p = Lawnmower(field) if setup.startswith("lawnmower") else InfoGain(field, closeup="closeup" in setup)
    p.name = setup
    return p


def run_batch(a, b):
    f = Field()
    prior = drone_prior(f)
    csv = RES / f"runs_{a}_{b}.csv"
    for seed in range(a, b):
        for setup in SETUPS:
            if setup.endswith("prior") and prior is None:
                continue
            t = time.time()
            r = run_mission(f, make(f, setup), seed, BUDGET_M,
                            prior=prior if setup.endswith("prior") else None)
            r["seconds"] = round(time.time() - t, 1)
            errs = r.pop("errors")
            pd.DataFrame(dict(planner=setup, seed=seed, error_m=errs)).to_csv(
                RES / f"errors_{a}_{b}.csv", mode="a", header=not (RES / f"errors_{a}_{b}.csv").exists(), index=False)
            pd.DataFrame([r]).to_csv(csv, mode="a", header=not csv.exists(), index=False)
            print(f"seed {seed:3d} {setup:24s} within 10 m: found {r['found_10']:2d}/{r['n_vents']}, "
                  f"false {r['false_10']:2d}, first {r['first_10']:7.0f} m | within 25 m: found "
                  f"{r['found_25']:2d} | median error {r['median_error_m']:4.1f} m, {r['seconds']:5.1f} s", flush=True)


def summarise(d, order):
    g = d.groupby("planner").agg(
        runs=("seed", "size"),
        first_find_m=("first_10", "median"),
        never_found=("first_10", lambda s: int(s.isna().sum())),
        found_10=("found_10", "mean"),
        false_10=("false_10", "mean"),
        found_15=("found_15", "mean"),
        false_15=("false_15", "mean"),
        found_25=("found_25", "mean"),
        false_25=("false_25", "mean"),
        median_error_m=("median_error_m", "median"),
        nav_error_end_m=("nav_error_end_m", "median"),
    ).reindex([s for s in order if s in set(d.planner)])
    g.insert(5, "precision_10", g.found_10 / (g.found_10 + g.false_10))
    return g


def report():
    d = pd.concat([pd.read_csv(p) for p in sorted(RES.glob("runs_*.csv"))]).drop_duplicates(["planner", "seed"], keep="last")
    g = summarise(d, SETUPS)
    print(f"{len(d.seed.unique())} seeds, budget {BUDGET_M / 1000:.0f} km, "
          f"{int(d.n_vents.iloc[0])} vents in the bay. Medians/means per dive; "
          f"found/false within 10, 15 and 25 m of a true vent:")
    print(g.round(2).to_string())
    g.round(3).to_csv(RES / "summary.csv")
    figures(d)


def figures(d):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    f = Field()
    prior = drone_prior(f)
    colors = {"lawnmower": "#9a9a9a", "adaptive": "#9ec5f0",
              "adaptive+closeup": "#3b82d6", "adaptive+closeup+prior": "#0b3d91"}

    # Fig 1: example tracks + final belief maps, same seed
    seed = int(d.seed.min())
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    for ax, setup in zip(axes, ["lawnmower", "adaptive+closeup"]):
        r = run_mission(f, make(f, setup), seed, BUDGET_M,
                        prior=prior if setup.endswith("prior") else None, keep_track=True)
        ax.pcolormesh(f.xs, f.ys, r["grid"], cmap="Blues", vmin=0, vmax=1, shading="auto")
        tr = r["track"]
        ax.plot(tr[:, 0], tr[:, 1], color="#444", lw=0.6, alpha=0.8, label="path")
        ax.scatter(tr[tr[:, 4] > 0, 0], tr[tr[:, 4] > 0, 1], s=6, color="#e0791b", label="detections", zorder=3)
        ax.scatter(f.vents.x, f.vents.y, marker="^", s=70, facecolor="none",
                   edgecolor="k", lw=1.2, label="true vents", zorder=4)
        for (x, y, _), e in zip(r["reports_xy"], r["errors"]):
            ax.scatter(x, y, marker="o" if e <= 10 else "x", s=40,
                       color="#1a9850" if e <= 10 else "#d73027", zorder=5)
        ax.set_title(f"{setup}: {r['found_10']} of {r['n_vents']} vents found within 10 m, "
                     f"{r['false_10']} false reports\n(simulated, 15 km, seed {seed}; shading = final belief map)",
                     fontsize=10)
        ax.set_aspect("equal")
        ax.set_xlabel("east (m)")
    axes[0].set_ylabel("north (m)")
    from matplotlib.lines import Line2D
    extra = [Line2D([], [], marker="o", ls="", color="#1a9850", label="report within 10 m of a vent"),
             Line2D([], [], marker="x", ls="", color="#d73027", label="report > 10 m off")]
    h, _ = axes[0].get_legend_handles_labels()
    axes[1].legend(handles=h + extra, loc="upper right", fontsize=8, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(FIG / "fig1_example_dives.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Fig 2: performance across seeds
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    order = [s for s in SETUPS if s in set(d.planner)]
    for ax, col, lab in zip(axes, ["first_10", "found_10", "false_10"],
                            ["distance to first vent (m)\n(lower is better)",
                             "vents found within 10 m, in 15 km\n(higher is better)",
                             "reports more than 10 m off\n(lower is better)"]):
        data = [d.loc[d.planner == s, col].fillna(BUDGET_M if col == "first_10" else 0) for s in order]
        bp = ax.boxplot(data, patch_artist=True, widths=0.6, medianprops=dict(color="k"))
        for patch, s in zip(bp["boxes"], order):
            patch.set_facecolor(colors[s])
        ax.set_xticks(range(1, len(order) + 1), [s.replace("+", "\n+") for s in order], fontsize=8)
        ax.set_ylabel(lab)
        ax.grid(axis="y", color="#e6e6e6")
        ax.set_axisbelow(True)
    fig.suptitle(f"{len(d.seed.unique())} simulated dives per set-up (seeds {int(d.seed.min())}-{int(d.seed.max())}), "
                 f"Paleochori Bay: 14 vents, unknown current, noisy sensor, EKF navigation, GPS fix every 1 km",
                 fontsize=11)
    fig.tight_layout()
    fig.text(0.01, -0.03, "First panel: a dive that found no vent within 10 m is counted as the full 15 km "
             "(15,000 m), which is why the lawnmower's upper whisker sits exactly there.",
             fontsize=9, color="#444444", ha="left")
    fig.savefig(FIG / "fig2_performance.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Fig 3: how far off are the reports? (all reports, all dives)
    e = pd.concat([pd.read_csv(p) for p in sorted(RES.glob("errors_*.csv"))])
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for s in order:
        x = np.sort(e.loc[e.planner == s, "error_m"].values)
        if len(x):
            ax.step(x, np.arange(1, len(x) + 1) / len(x), where="post", color=colors[s], lw=2,
                    label=f"{s} (median {np.median(x):.0f} m)")
    for r in (10, 25):
        ax.axvline(r, color="#bbbbbb", lw=1, ls="--", zorder=0)
        ax.text(r + 0.5, 0.03, f"{r} m", color="#777777", fontsize=8)
    ax.set_xlim(0, 60)
    ax.set_ylim(0, 1)
    ax.set_xlabel("distance from a reported vent to the nearest true vent (m)")
    ax.set_ylabel("share of reports this close or closer")
    ax.grid(color="#eeeeee")
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", fontsize=8, framealpha=0.95)
    ax.set_title(f"How accurate are the vent reports? (simulated, {d.seed.nunique()} dives per set-up)", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "fig3_report_accuracy.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("figures in", FIG)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "report":
        report()
    else:
        a, b = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (200, 205)
        run_batch(a, b)
