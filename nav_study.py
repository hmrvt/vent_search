"""
nav_study.py: does better navigation give better vent positions, and how
often should the vehicle surface for GPS?

Part A, navigation alone: random survey legs over the bay (DVL dropouts near
vents, current 0.08 m/s), dead reckoning vs EKF, GPS every 2 km. Position
error against distance travelled, and the EKF's own 1-sigma estimate.

Part B, the full search (adaptive + close-up + drone prior), seeds 100-109:
  perfect navigation, and dead reckoning / EKF with GPS every 0.5, 1, 2 or
  4 km or never. Each surfacing costs 40 m of the 15 km budget.

  python nav_study.py A
  python nav_study.py B dr 1000      one configuration (mode, GPS interval in m; 0 = never)
  python nav_study.py B all
  python nav_study.py report         figures/fig4_navigation.png, fig5_surfacing.png
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

from ventsearch.field import Field
from ventsearch.nav import Navigator
from ventsearch.mission import run_mission, dvl_dropout, CURRENT_MS
from compare import make, drone_prior

HERE = Path(__file__).resolve().parent
RES, FIG = HERE / "results", HERE / "figures"
SEEDS_B = range(100, 110)
INTERVALS = [500, 1000, 2000, 4000, 0]


def part_a(n_seeds=20, length_m=8000.0):
    f = Field()
    drop = dvl_dropout(f)
    rows = []
    for mode in ["dr", "ekf"]:
        for seed in range(n_seeds):
            rng = np.random.default_rng(seed)
            theta = rng.uniform(0, 2 * np.pi)
            nav = Navigator(f.x0 + 50, f.y0 + 50, np.random.default_rng(1000 + seed), mode=mode,
                            gps_every_m=2000, dropout=drop,
                            current=lambda: CURRENT_MS * np.array([np.cos(theta), np.sin(theta)]))
            dist = 0.0
            while dist < length_m:
                wp = np.array([rng.uniform(f.x0, f.x1), rng.uniform(f.y0, f.y1)])
                while dist < length_m and np.hypot(*(wp - nav.estimate)) > 5:
                    v = wp - nav.estimate
                    dist += nav.move(*(v / np.hypot(*v) * 5))
                    rows.append(dict(mode=mode, seed=seed, dist=dist, err=nav.error, sigma=nav.sigma))
    pd.DataFrame(rows).to_csv(RES / "nav_partA.csv", index=False)
    print("part A done")


def part_b(mode, interval):
    f = Field()
    prior = drone_prior(f)
    rows = []
    for seed in SEEDS_B:
        p = make(f, "adaptive+closeup+prior")
        r = run_mission(f, p, seed, 15000, prior=prior,
                        nav_kw=dict(mode=mode, gps_every_m=interval))
        r.pop("errors")
        rows.append(dict(mode=mode, gps_every_m=interval, **r))
        print(mode, interval, seed, r["found_10"], r["false_10"], round(r["median_error_m"], 1),
              round(r["nav_error_mean_m"], 1), flush=True)
    pd.DataFrame(rows).to_csv(RES / f"nav_partB_{mode}_{interval}.csv", index=False)


def report():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {"dr": "#c26a1d", "ekf": "#1f6fd1", "perfect": "#555555"}
    lab = {"dr": "dead reckoning", "ekf": "EKF", "perfect": "perfect navigation"}

    # Fig 4: navigation error vs distance
    a = pd.read_csv(RES / "nav_partA.csv")
    a["bin"] = (a.dist // 100) * 100 + 50
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for mode in ["dr", "ekf"]:
        g = a[a["mode"] == mode].groupby("bin").err
        med, lo, hi = g.median(), g.quantile(0.1), g.quantile(0.9)
        ax.fill_between(med.index, lo, hi, color=col[mode], alpha=0.15, lw=0)
        ax.plot(med.index, med, color=col[mode], lw=2, label=f"{lab[mode]}: median and 10-90% range")
    sig = a[a["mode"] == "ekf"].groupby("bin").sigma.median()
    ax.plot(sig.index, sig, color=col["ekf"], lw=1.2, ls="--", label="EKF's own 1-sigma estimate")
    for k in range(1, 4):
        ax.axvline(2000 * k, color="#bbbbbb", lw=0.8, zorder=0)
    ax.set_xlim(0, 8000)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("distance travelled (m)")
    ax.set_ylabel("position error (m)")
    ax.set_title("Navigation alone (simulated): random survey legs over the bay, DVL drops out near vents,\n"
                 f"GPS fix every 2 km (grey lines); {a.seed.nunique()} runs per method", fontsize=10)
    ax.grid(axis="y", color="#eeeeee")
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.text(0.01, -0.04, "Before the first GPS fix (0-2 km) the EKF has not yet learned the compass offset and "
             "gyro bias,\nso until then it performs like dead reckoning.", fontsize=9, color="#444444", ha="left")
    fig.savefig(FIG / "fig4_navigation.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Fig 5: search quality vs surfacing interval
    b = pd.concat(pd.read_csv(p) for p in sorted(RES.glob("nav_partB_*.csv")))
    g = b.groupby(["mode", "gps_every_m"]).agg(found=("found_10", "mean"), false=("false_10", "mean"),
                                               err=("median_error_m", "median"),
                                               nav=("nav_error_mean_m", "median")).reset_index()
    g.round(2).to_csv(RES / "nav_partB_summary.csv", index=False)
    print(g.round(2).to_string(index=False))
    xs = {500: 0, 1000: 1, 2000: 2, 4000: 3, 0: 4}
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9))
    for ax, colname, ylab in zip(axes, ["nav", "err", "found"],
                                 ["mean navigation error (m)", "median report error (m)",
                                  "vents found within 10 m"]):
        for mode in ["dr", "ekf"]:
            h = g[g["mode"] == mode].copy()
            h["x"] = h.gps_every_m.map(xs)
            h = h.sort_values("x")
            ax.plot(h.x, h[colname], "o-", color=col[mode], lw=2, label=lab[mode])
        pf = g[g["mode"] == "perfect"]
        if len(pf):
            ax.axhline(pf[colname].iloc[0], color=col["perfect"], ls="--", lw=1.2, label=lab["perfect"])
        ax.set_xticks(range(5), ["0.5 km", "1 km", "2 km", "4 km", "never"])
        ax.set_xlabel("surface for GPS every")
        ax.set_ylabel(ylab)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", color="#eeeeee")
    axes[0].legend(fontsize=8)
    fig.suptitle(f"Full search, simulated (adaptive + close-up + drone prior), {b.seed.nunique()} dives per point "
                 f"(seeds {int(b.seed.min())}-{int(b.seed.max())}); each surfacing costs 40 m", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "fig5_surfacing.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("figures in", FIG)


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else "report"
    if arg == "A":
        part_a()
    elif arg == "B":
        if sys.argv[2] == "all":
            part_b("perfect", 0)
            for m in ["dr", "ekf"]:
                for i in INTERVALS:
                    part_b(m, i)
        else:
            part_b(sys.argv[2], int(sys.argv[3]))
    else:
        report()
