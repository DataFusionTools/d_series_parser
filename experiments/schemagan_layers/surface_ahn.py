"""Real-coordinate frame + AHN ground surface for the SchemaGAN layer polygons.

STATUS: ADOPTED.
Real coordinates from the frame JSON + AHN ground surface, used by the pipeline.

Pixel mapping (vow_schGAN cs_mask): column c spans [c*cw, (c+1)*cw] m along the section, row r spans
[top - (r+1)*rh, top - r*rh] m NAP; a cell is soil if its centre lies at or below the ground (AHN profile,
linearly interpolated at the column centre). Hence the true ground is within rh/2 of the top soil pixel.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from shapely.geometry import LineString, Polygon
from config import AHN

DP_TOL = 0.05          # m, Douglas-Peucker thinning of the AHN line


def load_frame(sec, folder=AHN):
    fr = json.loads((folder / f"{sec}_schemagan_frame.json").read_text())
    p = pd.read_csv(folder / fr["profile_csv"])
    p.columns = [c.lower() for c in p.columns]
    p = p.dropna(subset=["dist", "elev_nap"]).sort_values("dist")
    return fr, p["dist"].to_numpy(float), p["elev_nap"].to_numpy(float)


def check_mask(fr, dist, elev, mask):
    """The frame + profile must reproduce the SchemaGAN mask exactly, otherwise the mapping is wrong."""
    cw, rh, top = fr["col_width_m"], fr["row_height_m"], fr["top_m_nap"]
    h, w = mask.shape
    g = np.interp((np.arange(w) + 0.5) * cw, dist, elev)
    rebuilt = (top - (np.arange(h) + 0.5) * rh)[:, None] <= g[None, :]
    return int((rebuilt != mask).sum())


def ground_line(fr, dist, elev, tol=DP_TOL):
    """AHN line over exactly [left_m, right_m], thinned with Douglas-Peucker (tol in m)."""
    x0, x1 = 0.0, fr["n_cols"] * fr["col_width_m"]        # = right_m, but bit-identical to the pixel edges
    inside = (dist > x0) & (dist < x1)
    xs = np.r_[x0, dist[inside], x1]
    zs = np.r_[np.interp(x0, dist, elev), elev[inside], np.interp(x1, dist, elev)]
    return np.asarray(LineString(np.c_[xs, zs]).simplify(tol, preserve_topology=False).coords)


def clip_to_ground(lab, mat, fr, line):
    """Pixel layers -> polygons in real coordinates whose top is the AHN line.

    The top soil pixel of every column is extended upward, then everything is cut at the AHN line: pixel tops
    above the ground are removed, gaps between pixel top and ground go to the layer directly underneath.
    Returns [dict(label, cls, poly)] forming a valid coverage (shared vertices on shared edges)."""
    cw, rh, top = fr["col_width_m"], fr["row_height_m"], fr["top_m_nap"]
    bot = top - lab.shape[0] * rh                         # = bottom_m_nap, but bit-identical to the pixel edges
    sky = max(top, line[:, 1].max()) + 5.0
    soil = lab > 0
    first = np.argmax(soil, axis=0)
    labels = {}
    for i in np.unique(lab[soil]):
        rr, cc = np.nonzero(lab == i)
        z_hi = np.where(rr == first[cc], sky, top - rr * rh)
        g = shapely.union_all(shapely.box(cc * cw, top - (rr + 1) * rh, (cc + 1) * cw, z_hi))
        labels[int(i)] = shapely.segmentize(g, min(cw, rh))
    ground = Polygon(np.r_[[[line[0, 0], bot]], line, [[line[-1, 0], bot]]])

    rings = [r for g in labels.values() for r in [g.exterior, *g.interiors]] + [ground.exterior]
    faces = shapely.polygonize(list(shapely.node(shapely.GeometryCollection(rings)).geoms)).geoms
    per = {i: [] for i in labels}
    for f in faces:
        rp = f.representative_point()
        if not ground.contains(rp):
            continue
        per[next(i for i, g in labels.items() if g.contains(rp))].append(f)
    polys = {i: shapely.coverage_union_all(fs) for i, fs in per.items() if fs}

    # a thin top layer can be cut into pieces by the ground line: give stray pieces to the neighbour they
    # share the longest edge with
    out = {}
    stray = []
    for i, g in polys.items():
        parts = sorted(getattr(g, "geoms", [g]), key=lambda q: -q.area)
        out[i] = parts[0]
        stray += [(i, q) for q in parts[1:]]
    for i, q in stray:
        j = max((j for j in out if j != i), key=lambda j: q.boundary.intersection(out[j].boundary).length)
        out[j] = shapely.coverage_union_all([out[j], q])
    cls = {int(i): int(mat[lab == i][0]) for i in out}
    items = [dict(label=i, cls=cls[i], poly=g) for i, g in out.items()]
    assert all(p["poly"].geom_type == "Polygon" for p in items)
    assert shapely.coverage_is_valid([p["poly"] for p in items]), "clipped coverage invalid"
    assert abs(sum(p["poly"].area for p in items) - ground.area) < 1e-6 * ground.area, "area mismatch"
    return items, ground, len(stray)


def drop_frame_vertices(polys, x0, x1, zb, eps=1e-6):
    """Remove collinear vertices on the model bottom and sides (left over from the pixel grid).

    A vertex is removed only if it and both its neighbours lie on the same frame side; junctions between two
    layers on the frame always have one neighbour inside the model, so the coverage stays noded."""
    def side(x, z):
        return 1 if abs(x - x0) < eps else 2 if abs(x - x1) < eps else 3 if abs(z - zb) < eps else 0

    out = []
    for p in polys:
        r = list(p["poly"].exterior.coords)[:-1]
        s = [side(*v) for v in r]
        keep = [v for k, v in enumerate(r) if not (s[k] and s[k - 1] == s[k] == s[(k + 1) % len(r)])]
        out.append(dict(p, poly=Polygon(keep, [h.coords for h in p["poly"].interiors])))
    assert shapely.coverage_is_valid([p["poly"] for p in out])
    return out
