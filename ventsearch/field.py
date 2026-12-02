"""
field.py: the simulated seafloor ("ground truth") built from public data.

Data (in data/, CC-BY 4.0): Pichler, Rovere & Khimasia (2020), PANGAEA,
doi:10.1594/PANGAEA.915878.
140 diver measurements of sediment temperature at 10 cm depth in Paleochori
Bay, Milos, each with latitude, longitude and water depth.

What this module builds
  * a local x/y grid in metres (x east, y north) over the bay
  * water depth everywhere, by inverse-distance weighting of the 140 depths
  * sediment temperature everywhere, the same way (the "diffuse venting" field)
  * a list of discrete vents: measurement points >= VENT_T_MIN, merged when they
    lie within MERGE_M of each other. These are the targets the AUV must find.

The 140 points are where divers went, not a random sample, so the true vent
field is surely richer than this. That is fine for a simulator: the AUV never
sees these numbers, only the plume signal they produce.

Second, independent data set: Khimasia, Rovere & Pichler (2020), J. Maps
16(2), shapefiles from drone imagery of bacterial mats (a surface sign of
venting) and sea grass (which does not grow on hot sediment). habitat()
turns them into per-cell mat cover and a sea-grass mask on the same grid
(needs `pip install pyshp`). They are NOT used to place the true vents, so
they can serve as an honest prior: "a drone flew the bay before the AUV".
"""
import os
from io import StringIO
from pathlib import Path
import numpy as np
import pandas as pd

# Data ship with the repository (data/); VENTSEARCH_DATA overrides the location.
DATA = Path(os.environ.get("VENTSEARCH_DATA", Path(__file__).resolve().parent.parent / "data"))
TEMP_FILE = DATA / "Paleochori_Bay_temperature.tab"
SHAPE_DIR = DATA / "shapefiles"

VENT_T_MIN = 90.0      # degC at 10 cm: "vent" rather than warm sediment
MERGE_M = 20.0         # points closer than this are one vent
T_AMBIENT = 22.0       # bottom water, degC
CELL_M = 10.0          # grid resolution used by the simulator and the belief map
PAD_M = 60.0           # margin around the measured area


def load_points():
    text = TEMP_FILE.read_text(encoding="utf-8").split("*/\n", 1)[1]
    d = pd.read_csv(StringIO(text), sep="\t")
    d = d.rename(columns={"Latitude": "lat", "Longitude": "lon",
                          "Elevation [m]": "elev", "Temp [°C]": "T"})
    lat0, lon0 = d.lat.min(), d.lon.min()
    d["x"] = (d.lon - lon0) * 111_320 * np.cos(np.radians(d.lat.mean()))
    d["y"] = (d.lat - lat0) * 110_540
    d["depth"] = -d.elev
    d.attrs["origin"] = (lat0, lon0, d.lat.mean())
    return d[["Event 2", "lat", "lon", "x", "y", "depth", "T"]].rename(columns={"Event 2": "id"})


def idw(px, py, pv, gx, gy, power=2.0, k=8):
    """Inverse-distance weighting from k nearest points (no scipy needed)."""
    P = np.c_[px, py]
    G = np.c_[gx.ravel(), gy.ravel()]
    d2 = ((G[:, None, :] - P[None, :, :]) ** 2).sum(-1)
    idx = np.argsort(d2, axis=1)[:, :k]
    dn = np.take_along_axis(d2, idx, 1)
    w = 1.0 / np.maximum(dn, 1.0) ** (power / 2)
    return ((w * np.asarray(pv)[idx]).sum(1) / w.sum(1)).reshape(gx.shape)


def merge_vents(pts):
    hot = pts[pts["T"] >= VENT_T_MIN].sort_values("T", ascending=False)
    vents = []
    for _, r in hot.iterrows():
        if all(np.hypot(r.x - v["x"], r.y - v["y"]) > MERGE_M for v in vents):
            vents.append(dict(id=r.id, x=r.x, y=r.y, depth=r.depth, T=r["T"]))
    return pd.DataFrame(vents)


class Field:
    """Ground truth. Grid arrays are indexed [iy, ix]."""

    def __init__(self, cell=CELL_M):
        self.pts = load_points()
        p = self.pts
        self.origin = p.attrs["origin"]
        self.x0, self.y0 = p.x.min() - PAD_M, p.y.min() - PAD_M
        self.x1, self.y1 = p.x.max() + PAD_M, p.y.max() + PAD_M
        self.cell = cell
        self.xs = np.arange(self.x0 + cell / 2, self.x1, cell)
        self.ys = np.arange(self.y0 + cell / 2, self.y1, cell)
        self.gx, self.gy = np.meshgrid(self.xs, self.ys)
        self.depth = idw(p.x, p.y, p.depth, self.gx, self.gy)
        self.t_sed = idw(p.x, p.y, p["T"], self.gx, self.gy)
        self.vents = merge_vents(p)
        self.vents["strength"] = vent_strength(self.vents["T"], self.vents["depth"])

    def to_xy(self, lon, lat):
        lat0, lon0, latm = self.origin
        lon, lat = np.asarray(lon), np.asarray(lat)
        return (lon - lon0) * 111_320 * np.cos(np.radians(latm)), (lat - lat0) * 110_540

    @property
    def shape(self):
        return self.gx.shape

    def inside(self, x, y):
        return (self.x0 <= x <= self.x1) and (self.y0 <= y <= self.y1)

    def sample_grid(self, arr, x, y):
        ix = int(np.clip((x - self.x0) // self.cell, 0, len(self.xs) - 1))
        iy = int(np.clip((y - self.y0) // self.cell, 0, len(self.ys) - 1))
        return arr[iy, ix]


# ----------------------------------------------------------------------------
# How much dissolved tracer a vent puts into the bottom water.
# Heat and gas both scale with how hot the vent is. Gas only becomes a
# *dissolved* signal if bubbles dissolve before they reach the surface, and in
# 2-20 m of water much of it does not (Leifer & Patro 2002: CO2 bubble
# equilibration time ~10 s at r = 5 mm, rise speed ~0.25 m/s). Deeper vents
# therefore give a stronger dissolved plume per unit of gas.
# ----------------------------------------------------------------------------
TAU_BUBBLE_S = 10.0
V_RISE = 0.25


def dissolved_share(depth_m):
    return 1.0 - np.exp(-(np.asarray(depth_m) / V_RISE) / TAU_BUBBLE_S)


def vent_strength(T, depth_m):
    """Source strength in arbitrary tracer units (heat term + dissolved gas term)."""
    heat = (np.asarray(T) - T_AMBIENT) / 100.0
    return 4.0 * heat * (0.5 + dissolved_share(depth_m))


def habitat(field):
    """Per-cell bacterial-mat cover (fraction of cell area) and sea-grass mask,
    from the Khimasia et al. (2020) shapefiles. Returns (None, None) if absent."""
    if not (SHAPE_DIR / "Bacterial_mats.shp").exists():
        return None, None
    try:
        import shapefile                  # pip install pyshp
    except ImportError:
        print("habitat layers skipped: install pyshp (pip install pyshp, or apt install python3-pyshp)")
        return None, None
    from matplotlib.path import Path as MPath
    f = field
    mats = np.zeros(f.shape)
    for shp in ("Bacterial_mats", "Former_bacterial_mats"):
        w = 1.0 if shp == "Bacterial_mats" else 0.3      # former mats: weaker hint
        for s in shapefile.Reader(str(SHAPE_DIR / shp)).shapes():
            x, y = f.to_xy(*np.array(s.points).T)
            area = 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))
            ix = int((x.mean() - f.x0) // f.cell)
            iy = int((y.mean() - f.y0) // f.cell)
            if 0 <= iy < f.shape[0] and 0 <= ix < f.shape[1]:
                mats[iy, ix] += w * area
    mats = np.clip(mats / f.cell ** 2, 0, 1)
    grass = np.zeros(f.shape, bool)
    centres = np.c_[f.gx.ravel(), f.gy.ravel()]
    for s in shapefile.Reader(str(SHAPE_DIR / "Sea_grass")).shapes():
        pts = np.array(s.points)
        parts = list(s.parts) + [len(pts)]
        for a, b in zip(parts[:-1], parts[1:]):
            x, y = f.to_xy(*pts[a:b].T)
            grass |= MPath(np.c_[x, y]).contains_points(centres).reshape(f.shape)
    return mats, grass


if __name__ == "__main__":
    f = Field()
    print(f"grid {f.shape[1]} x {f.shape[0]} cells of {f.cell:.0f} m "
          f"({f.x1 - f.x0:.0f} x {f.y1 - f.y0:.0f} m)")
    print(f"depth {f.depth.min():.1f}-{f.depth.max():.1f} m")
    print(f"{len(f.vents)} vents (>= {VENT_T_MIN:.0f} C, merged within {MERGE_M:.0f} m):")
    print(f.vents.round(2).to_string(index=False))
    mats, grass = habitat(f)
    if mats is None:
        print("no shapefiles found in", SHAPE_DIR)
    else:
        print(f"mat cover: {(mats > 0).sum()} cells with mats, max {mats.max():.2f}; "
              f"sea grass in {grass.sum()} cells ({grass.mean():.0%})")
        vix = ((f.vents.x - f.x0) // f.cell).astype(int); viy = ((f.vents.y - f.y0) // f.cell).astype(int)
        print("vents in a cell with mats:", int((mats[viy, vix] > 0).sum()), "of", len(f.vents),
              "| on sea grass:", int(grass[viy, vix].sum()))
