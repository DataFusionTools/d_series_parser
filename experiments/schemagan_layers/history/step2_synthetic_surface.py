"""Prototype: de-quantise the top surface line only (no change to the pipeline yet).

STATUS: HISTORY (development only, not the current method), step 2 (ground surface). Synthetic top surface from the mask staircase: S1 (ramps) and S2
(Gaussian), in pixel units. Not adopted: the AHN ground line is used (d_series_parser.schemagan_layers.geometry). S1 remains
the fallback idea for sections without a surface line.
Output: local_data/history/step2_ground_surface_alternatives/synthetic_surface/
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # method modules + config
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import shapely
from scipy.ndimage import gaussian_filter1d

from segmentation import load
from step2_stair_step_diagnosis import PIPE, angles, read, top_line
from config import HISTORY, SCHEMAGAN

OUT = HISTORY / "step2_ground_surface_alternatives" / "synthetic_surface"
OUT.mkdir(parents=True, exist_ok=True)
DX = DZ = 1.0
RAMP = 8.0       # m: longest ramp that replaces one isolated 1-pixel step (1:8)
SIGMA = 2.0      # m: Gaussian smoothing of the height profile (S2)
DP_TOL = 0.25    # m: final Douglas-Peucker on the surface line


def treads(zc):
    """Runs of constant surface level: list of [x0, x1, z]."""
    cut = np.flatnonzero(np.diff(zc)) + 1
    return [[a * DX, b * DX, zc[a]] for a, b in zip(np.r_[0, cut], np.r_[cut, len(zc)])]


def drop_spikes(t):
    """A run shorter than 2 m with the SAME level on both sides is a 1-column bump/notch: flatten it."""
    changed = True
    while changed:
        changed = False
        for i in range(1, len(t) - 1):
            if t[i][1] - t[i][0] < 2 * DX and t[i - 1][2] == t[i + 1][2] != t[i][2]:
                t[i - 1][1] = t[i + 1][1]
                del t[i:i + 2]
                changed = True
                break
    return t


def s1_ramps(zc):
    """S1: every step becomes a ramp through its midpoint; ramp limited by RAMP and half the neighbouring runs."""
    t = drop_spikes(treads(zc))
    pts = [(t[0][0], t[0][2])]
    for a, b in zip(t[:-1], t[1:]):
        h = min(RAMP / 2, (a[1] - a[0]) / 2, (b[1] - b[0]) / 2)
        pts += [(a[1] - h, a[2]), (a[1] + h, b[2])]
    pts.append((t[-1][1], t[-1][2]))
    return dp(np.array(pts))


def s2_gauss(zc):
    """S2: Gaussian smoothing of the height profile (spikes removed first), then Douglas-Peucker."""
    t = drop_spikes(treads(zc))
    z = np.concatenate([np.full(int(round((b - a) / DX)), lvl) for a, b, lvl in t])
    zs = gaussian_filter1d(z, SIGMA / DX, mode="nearest")
    x = np.r_[0, (np.arange(len(z)) + 0.5) * DX, len(z) * DX]
    return dp(np.c_[x, np.r_[zs[0], zs, zs[-1]]])


def dp(line):
    return np.asarray(shapely.simplify(shapely.LineString(line), DP_TOL, preserve_topology=False).coords)


def stats(line, ref):
    seg, turn, _ = angles(line)
    dev = np.abs(np.interp(ref[:, 0], line[:, 0], line[:, 1]) - ref[:, 1]).max()
    return (f"{len(line)} vertices, steepest {seg.max():.0f}°, {np.sum(seg > 45)} segments > 45°, "
            f"{np.sum(turn > 60)} corners > 60°, max |dz| to pixel staircase {dev:.2f} m")


lines_txt = []
for sec in ("cs_O62,7", "cs_O63,5", "cs_O65,7"):
    ic, mask = load(SCHEMAGAN / f"{sec}_schemagan_output_masked.csv")
    zc = -np.argmax(mask, axis=0) * DZ                     # top edge of the highest soil pixel per column
    ref = np.c_[(np.arange(len(zc)) + 0.5) * DX, zc]       # staircase sampled at column centres
    sim = read(PIPE / sec / "step4_dstability_layers.geojson")
    cur = top_line(sim)
    variants = [("now: 2 m coverage_simplify", cur, "k"), ("S1: ramp every 1-px step", s1_ramps(zc), "tab:red"),
                ("S2: smoothed height profile", s2_gauss(zc), "tab:green")]
    lines_txt.append(sec)
    lines_txt += [f"  {n:30s} {stats(l, ref)}" for n, l, _ in variants]

    zooms = [(5, 45), (80, 215), (255, 330)] if sec != "cs_O65,7" else [(5, 45), (85, 215), (360, 420)]
    fig = plt.figure(figsize=(16, 10))
    ax = fig.add_axes([0.04, 0.62, 0.94, 0.33])
    ax.fill_between(ref[:, 0], zc, zc.min() - 10, step="mid", color="0.92")
    ax.plot(*top_line(read(PIPE / sec / "step2_raw_polygons.geojson")).T, color="tab:blue", lw=0.7,
            label="raw pixel staircase")
    for n, l, c in variants:
        ax.plot(*l.T, color=c, lw=1.3, label=n)
    for x0, x1 in zooms:
        ax.axvspan(x0, x1, color="gold", alpha=0.15)
    ax.set_xlim(0, ref[-1, 0] + 0.5); ax.set_ylim(zc.min() - 3, zc.max() + 2)
    ax.set_title(f"{sec}: top surface options (vertical scale exaggerated; yellow = zooms below)", fontsize=11)
    ax.legend(fontsize=8, loc="lower left", ncol=4)
    for k, (x0, x1) in enumerate(zooms):
        for j, (n, l, c) in enumerate(variants):
            a = fig.add_axes([0.04 + k * 0.325, 0.05 + (2 - j) * 0.18, 0.29, 0.16])
            a.fill_between(ref[:, 0], zc, zc.min() - 10, step="mid", color="0.9")
            a.plot(*l.T, color=c, lw=1.8, marker="o", ms=2.5)
            sel = (ref[:, 0] > x0) & (ref[:, 0] < x1)
            a.set_xlim(x0, x1); a.set_ylim(zc[sel].min() - 1.5, zc[sel].max() + 1.5); a.set_aspect("equal")
            a.tick_params(labelsize=7); a.grid(lw=0.3)
            if k == 0:
                a.set_ylabel(n.split(":")[0], fontsize=9, color=c)
            if j == 0:
                a.set_title(f"zoom x = {x0}-{x1} m (equal scale; grey = pixels)", fontsize=9)
    fig.savefig(OUT / f"{sec}_surface_options.png", dpi=110)
    plt.close(fig)

(OUT / "options.txt").write_text("\n".join(lines_txt))
print("\n".join(lines_txt))
