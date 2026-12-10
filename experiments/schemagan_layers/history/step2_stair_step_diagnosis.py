"""Diagnose the top surface of method v2 after coverage_simplify: where do stair steps / 90 deg corners come from?

STATUS: HISTORY (development only, not the current method), step 2 (ground surface). Diagnosis of the 90-degree stair steps in the top surface of method
v2 (pixel scale, surface taken from the SchemaGAN mask). Led to using the AHN ground line.
Output: local_data/history/step2_ground_surface_alternatives/stair_step_diagnosis/
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # method modules + config
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import shapely

from segmentation import load
from config import HISTORY, SCHEMAGAN

PIPE = HISTORY / "earlier_versions" / "v2_smoothing_soft_barrier_pixel_scale"
OUT = HISTORY / "step2_ground_surface_alternatives" / "stair_step_diagnosis"
OUT.mkdir(parents=True, exist_ok=True)
STEEP = 45.0     # deg: segment steeper than this is flagged
SHARP = 60.0     # deg: turning angle above this is flagged


def read(path):
    return [shapely.from_geojson(json.dumps(f["geometry"])) for f in json.loads(Path(path).read_text())["features"]]


def top_line(polys):
    """Upper outline of the union, left edge -> right edge, as (n, 2) array."""
    ring = np.asarray(shapely.union_all(polys).exterior.coords)[:-1]
    xmin, xmax = ring[:, 0].min(), ring[:, 0].max()
    il = max(np.flatnonzero(np.isclose(ring[:, 0], xmin)), key=lambda i: ring[i, 1])
    ir = max(np.flatnonzero(np.isclose(ring[:, 0], xmax)), key=lambda i: ring[i, 1])
    n = len(ring)
    a = ring[[(il + k) % n for k in range((ir - il) % n + 1)]]
    b = ring[[(il - k) % n for k in range((il - ir) % n + 1)]]
    return a if a[:, 1].mean() > b[:, 1].mean() else b


def nodes_on_top(polys, line):
    """Surface vertices touched by >= 2 layers = where an internal boundary reaches the surface (fixed by the simplifier)."""
    out = []
    for p in line[1:-1]:
        pt = shapely.Point(p)
        if sum(q.boundary.distance(pt) < 1e-6 for q in polys) >= 2:
            out.append(p)
    return np.array(out).reshape(-1, 2)


def angles(line):
    d = np.diff(line, axis=0)
    seg = np.degrees(np.arctan2(np.abs(d[:, 1]), np.abs(d[:, 0])))           # 0 = flat, 90 = vertical
    h = np.degrees(np.arctan2(d[:, 1], d[:, 0]))
    turn = np.abs((np.diff(h) + 180) % 360 - 180)                             # 0 = straight
    return seg, turn, np.hypot(d[:, 0], d[:, 1])


def main():
    summary = []
    for sec in ("cs_O62,7", "cs_O63,5", "cs_O65,7"):
        ic, mask = load(SCHEMAGAN / f"{sec}_schemagan_output_masked.csv")
        top = np.argmax(mask, axis=0)
        steps = np.diff(top)
        raw = read(PIPE / sec / "step2_raw_polygons.geojson")
        sim = read(PIPE / sec / "step4_dstability_layers.geojson")
        lr, ls = top_line(raw), top_line(sim)
        nodes = nodes_on_top(sim, ls)
        seg, turn, length = angles(ls)
        steep = np.flatnonzero(seg > STEEP)
        sharp = np.flatnonzero(turn > SHARP) + 1
        is_node = lambda p: len(nodes) and np.min(np.hypot(*(nodes - p).T)) < 1e-6
        steep_pinned = sum(is_node(ls[i]) or is_node(ls[i + 1]) for i in steep)
        summary.append(
            f"{sec}: raw mask top: {np.count_nonzero(steps)} steps in {len(steps)} columns, step heights "
            f"{dict(zip(*np.unique(np.abs(steps[steps != 0]), return_counts=True)))} px; "
            f"simplified surface: {len(ls)} vertices, {len(nodes)} fixed layer nodes, "
            f"{len(steep)} segments > {STEEP:.0f} deg ({steep_pinned} touch a fixed node; lengths "
            f"{np.round(length[steep], 1).tolist()} m), {len(sharp)} corners turning > {SHARP:.0f} deg")

        # ---- figure: full section + zooms on the worst spots
        order = sorted(steep, key=lambda i: -seg[i])[:3]
        fig = plt.figure(figsize=(16, 9))
        ax = fig.add_axes([0.04, 0.58, 0.94, 0.36])
        for q in sim:
            ax.fill(*q.exterior.xy, fc="0.88", ec="0.6", lw=0.4)
        ax.plot(*lr.T, color="tab:blue", lw=0.8, label="raw pixel staircase (mask top)")
        ax.plot(*ls.T, color="k", lw=1.4, label="surface after 2 m coverage_simplify (= D-Stability surface)")
        ax.plot(*ls[np.unique(np.r_[steep, steep + 1])].T, "o", mfc="none", mec="red", ms=7,
                label=f"ends of segments steeper than {STEEP:.0f}°")
        if len(nodes):
            ax.plot(*nodes.T, "s", color="orange", ms=4, label="fixed node: layer boundary meets surface")
        for k, i in enumerate(order):
            ax.annotate(f"Z{k + 1}", ls[i], xytext=(0, 18), textcoords="offset points", color="red", ha="center",
                        fontsize=11, weight="bold", arrowprops=dict(arrowstyle="-", color="red"))
        zl = ls[:, 1]
        ax.set_xlim(0, ls[:, 0].max()); ax.set_ylim(zl.min() - 4, zl.max() + 2)
        ax.set_title(f"{sec}: top surface (vertical exaggeration {ax.get_data_ratio() and 1:.0f}x off; axes not equal)", fontsize=10)
        ax.set_title(f"{sec}: top surface only (vertical scale exaggerated)", fontsize=11)
        ax.legend(fontsize=8, loc="lower left", ncol=2)
        for k, i in enumerate(order):
            a = fig.add_axes([0.04 + k * 0.325, 0.05, 0.29, 0.44])
            x0 = ls[i, 0]
            for q in sim:
                a.fill(*q.exterior.xy, fc="0.88", ec="0.6", lw=0.4)
            a.plot(*lr.T, color="tab:blue", lw=1, marker=".", ms=3)
            a.plot(*ls.T, color="k", lw=1.8, marker="o", ms=3)
            a.plot(*ls[[i, i + 1]].T, color="red", lw=3)
            if len(nodes):
                a.plot(*nodes.T, "s", color="orange", ms=6)
            a.set_xlim(x0 - 15, x0 + 15); a.set_ylim(ls[i, 1] - 9, ls[i, 1] + 6); a.set_aspect("equal")
            a.set_title(f"Z{k + 1}: x = {x0:.0f} m, segment {seg[i]:.0f}° from horizontal, "
                        f"{length[i]:.1f} m long (equal scale)", fontsize=9)
            a.grid(lw=0.3)
        fig.savefig(OUT / f"{sec}_surface_problem.png", dpi=110)
        plt.close(fig)

    (OUT / "diagnosis.txt").write_text("\n".join(summary))
    print("\n".join(summary))


if __name__ == "__main__":
    main()
