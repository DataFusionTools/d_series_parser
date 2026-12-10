"""Part C: natural, smooth shared layer boundaries (applied to the chosen segmentation, B-coarse).

STATUS: HISTORY (development only, not the current method), step 3 (simplification). Smoothing of the layer boundaries: C1 (Chaikin corner cutting of the
internal boundaries) and C2 (raster blur), in pixel units. Rejected: looks artificial and does not
change the FoS. The method only simplifies (d_series_parser.schemagan_layers.geometry.simplify_boundaries).
Output: local_data/history/step3_simplification_alternatives/chaikin_smoothing/
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # method modules + config
import glob
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import shapely
from scipy import ndimage as ndi
from shapely.geometry import LineString

from segmentation import load, segment
from run_method import DX, DZ, Z_TOP, draw_polys, finish, legend
from config import HISTORY, SCHEMAGAN

DATA = str(SCHEMAGAN / "*.csv")
OUT = HISTORY / "step3_simplification_alternatives" / "chaikin_smoothing"
B_COARSE = dict()      # = the method's segmentation settings (Settings defaults)
TOL = 2.0


def polygonize(lab, mat, dx=DX, dz=DZ):
    polys = []
    for i in np.unique(lab[lab > 0]):
        rr, cc = np.nonzero(lab == i)
        g = shapely.coverage_union_all(shapely.box(cc * dx, Z_TOP - (rr + 1) * dz, (cc + 1) * dx, Z_TOP - rr * dz))
        assert g.geom_type == "Polygon", (i, g.geom_type)
        polys.append(dict(label=int(i), cls=int(mat[lab == i][0]), poly=shapely.segmentize(g, min(dx, dz))))
    return polys


def simplify(items, tol):
    g = shapely.coverage_simplify([p["poly"] for p in items], tol, simplify_boundary=True)
    assert shapely.coverage_is_valid(g)
    return [dict(p, poly=q) for p, q in zip(items, g)]


# ------------------------------------------------------------------ C1: bounded Chaikin on internal arcs
def chaikin(coords, n_iter, dmax):
    """Corner cutting with the cut limited to dmax (m) per corner; open-line endpoints stay fixed."""
    p = np.asarray(coords, float)
    closed = np.allclose(p[0], p[-1])
    for _ in range(n_iter):
        if len(p) < 3:
            break
        a, b = p[:-1], p[1:]
        seg = np.linalg.norm(b - a, axis=1, keepdims=True)
        t = np.minimum(0.25, dmax / np.maximum(seg, 1e-12))
        q = np.empty((2 * len(a), 2))
        q[0::2], q[1::2] = a + (b - a) * t, a + (b - a) * (1 - t)
        if closed:
            q = np.vstack([q, q[:1]])
        else:
            q[0], q[-1] = p[0], p[-1]
        p = q
    return p


def internal_arcs(items):
    polys = [p["poly"] for p in items]
    outer = shapely.coverage_union_all(polys).boundary.buffer(1e-6)
    merged = shapely.line_merge(shapely.union_all([g.boundary for g in polys]))
    arcs = list(getattr(merged, "geoms", [merged]))
    internal = [not outer.contains(a) for a in arcs]
    return arcs, internal


def bad_crossings(lines):
    tree = shapely.STRtree(lines)
    bad = set()
    for i, j in zip(*tree.query(lines, predicate="intersects")):
        if i >= j:
            continue
        ends = shapely.MultiPoint([*lines[i].boundary.geoms, *lines[j].boundary.geoms]).buffer(1e-6)
        if not ends.contains(lines[i].intersection(lines[j])):
            bad |= {i, j}
    return bad


def smooth_edges(items, n_iter=3, dmax=3.0):
    arcs, internal = internal_arcs(items)
    level = {k: dmax for k, ok in enumerate(internal) if ok}
    for _ in range(8):
        lines = [LineString(chaikin(a.coords, n_iter, level[k])) if level.get(k, 0) > 0.05 else a
                 for k, a in enumerate(arcs)]
        bad = bad_crossings(lines) & set(level)
        if not bad:
            break
        for k in bad:
            level[k] /= 2
    faces = list(shapely.polygonize(lines).geoms)
    out = []
    for p in items:
        ov = [f.intersection(p["poly"]).area for f in faces]
        out.append(dict(p, poly=faces[int(np.argmax(ov))]))
    assert len(faces) == len(items) and len({id(o["poly"]) for o in out}) == len(items), "topology changed"
    assert shapely.coverage_is_valid([o["poly"] for o in out])
    reduced = sum(1 for k in level if level[k] < dmax)
    return out, reduced


# ------------------------------------------------------------------ C2: smoothed indicator raster
def smooth_raster(lab, mask, k=4, sx=3.0, sz=0.5):
    fl = np.repeat(np.repeat(lab, k, 0), k, 1)
    fm = np.repeat(np.repeat(mask, k, 0), k, 1)
    best, out = np.full(fl.shape, -1.0), np.zeros_like(fl)
    for i in np.unique(lab[lab > 0]):
        s = ndi.gaussian_filter((fl == i).astype(float), (sz * k / DZ, sx * k / DX))
        upd = s > best
        best[upd], out[upd] = s[upd], i
    out[~fm] = 0
    for i in np.unique(out[out > 0]):
        cc, n = ndi.label(out == i)
        if n > 1:
            sizes = ndi.sum(np.ones_like(cc), cc, range(1, n + 1))
            out[(cc > 0) & (cc != np.argmax(sizes) + 1)] = 0
    hole = fm & (out == 0)
    if hole.any():
        idx = ndi.distance_transform_edt(out == 0, return_distances=False, return_indices=True)
        out[hole] = out[tuple(idx)][hole]
    return out


def fidelity(items, lab, mask):
    """Share of soil pixels whose centre falls in a polygon of a different layer than in the raster."""
    rr, cc = np.nonzero(mask)
    x, z = (cc + 0.5) * DX, Z_TOP - (rr + 0.5) * DZ
    got = np.zeros(rr.size, int)
    for p in items:
        got[shapely.contains_xy(p["poly"], x, z)] = p["label"]
    return float((got != lab[rr, cc]).mean())


def nverts(items):
    return sum(len(p["poly"].exterior.coords) - 1 + sum(len(r.coords) - 1 for r in p["poly"].interiors)
               for p in items)


def run(f):
    name = Path(f).stem.split("_schemagan")[0]
    ic, mask = load(f)
    h, w = ic.shape
    lab, mat = segment(ic, mask, **B_COARSE)
    raw = polygonize(lab, mat)
    simp = simplify(raw, TOL)
    c1, reduced = smooth_edges(simp)
    flab = smooth_raster(lab, mask)
    k = flab.shape[0] // h
    fmat = np.zeros_like(flab)
    for p in raw:
        fmat[flab == p["label"]] = p["cls"]
    c2 = simplify(polygonize(flab, fmat, DX / k, DZ / k), 1.0)
    rows = [("raw pixel staircase", raw), (f"current: coverage_simplify {TOL:g} m", simp),
            (f"C1: {TOL:g} m simplify + bounded Chaikin on internal boundaries (3 iterations, max 3 m cut per corner;"
             f" {reduced} arcs needed less smoothing)", c1),
            ("C2: smoothed indicator raster (4x upsample, sigma 3 m x 0.5 m) + 1 m simplify", c2)]
    lines = [name]
    for tag, view in (("full", (0, w * DX)), ("zoom_dike", (0, 260))):
        fig, axs = plt.subplots(len(rows), 1, figsize=(16, 2.9 * len(rows)))
        for ax, (title, items) in zip(axs, rows):
            draw_polys(ax, items, lw=0.6)
            fid = fidelity(items, lab, mask)
            finish(ax, f"{title}  ->  {len(items)} layers, {nverts(items)} vertices, "
                       f"{fid * 100:.1f}% of pixels moved to another layer", w)
            ax.set_xlim(*view)
            if tag == "full":
                lines.append(f"  {title[:40]:40s} layers {len(items):3d} vertices {nverts(items):5d} moved {fid * 100:.1f}%")
        legend(fig)
        fig.tight_layout(rect=(0, 0.03, 1, 1))
        fig.savefig(OUT / f"{name}_C_{tag}.png", dpi=110)
        plt.close(fig)
    print("\n".join(lines))
    return lines


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    files = sorted(glob.glob(DATA))
    if len(sys.argv) > 1:
        files = [f for f in files if sys.argv[1] in f]
    rep = [l for f in files for l in run(f)]
    (OUT / "summary.txt").write_text("\n".join(rep) + "\n")
