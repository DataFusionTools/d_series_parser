"""Steps 2 and 3: layer polygons in real coordinates with the AHN ground line as top surface, and simplification.

Pixel mapping (the SchemaGAN frame written by vow_schGAN, see its cs_matrix / cs_mask): column c spans
[left + c*cw, left + (c+1)*cw] m along the section, row r spans [top - (r+1)*rh, top - r*rh] m NAP; a cell is soil
if its centre lies at or below the ground (profile linearly interpolated at the column centre). Hence the true
ground is within rh/2 of the top soil pixel.
"""
import numpy as np
import shapely
from shapely.geometry import LineString, Polygon

SURFACE_TOL = 0.05     # m, Douglas-Peucker thinning of the AHN ground line
SIMPLIFY_TOL = 0.6     # m, coverage_simplify tolerance for the boundaries between layers


def frame_extent(frame):
    """(x_left, x_right, z_bottom, z_top) of the pixel grid, computed exactly like the pixel edges."""
    x0, cw, rh, top = frame.get("left_m", 0.0), frame["col_width_m"], frame["row_height_m"], frame["top_m_nap"]
    return x0, x0 + frame["n_cols"] * cw, top - frame["n_rows"] * rh, top


def check_mask(frame, dist, elev, mask):
    """Number of pixels where frame + ground profile do NOT reproduce the SchemaGAN mask (should be 0)."""
    x0, cw, rh, top = frame.get("left_m", 0.0), frame["col_width_m"], frame["row_height_m"], frame["top_m_nap"]
    h, w = mask.shape
    g = np.interp(x0 + (np.arange(w) + 0.5) * cw, dist, elev)
    rebuilt = (top - (np.arange(h) + 0.5) * rh)[:, None] <= g[None, :]
    return int((rebuilt != mask).sum())


def ground_line(frame, dist, elev, tol=SURFACE_TOL):
    """Ground profile over exactly the frame width, thinned with Douglas-Peucker (tol in m). Returns (n, 2)."""
    x0, x1, _, _ = frame_extent(frame)
    inside = (dist > x0) & (dist < x1)
    xs = np.r_[x0, dist[inside], x1]
    zs = np.r_[np.interp(x0, dist, elev), elev[inside], np.interp(x1, dist, elev)]
    return np.asarray(LineString(np.c_[xs, zs]).simplify(tol, preserve_topology=False).coords)


def clip_to_ground(lab, mat, frame, line):
    """Pixel layers -> polygons in real coordinates whose top is the ground line.

    The top soil pixel of every column is extended upward, then everything is cut at the ground line: pixel tops
    above the ground are removed, gaps between pixel top and ground go to the layer directly underneath.
    Returns ([dict(label, cls, poly)], ground polygon, number of re-assigned stray pieces); the polygons form a
    valid coverage (shared vertices on shared edges)."""
    x0, cw, rh, top = frame.get("left_m", 0.0), frame["col_width_m"], frame["row_height_m"], frame["top_m_nap"]
    bot = top - lab.shape[0] * rh
    sky = max(top, line[:, 1].max()) + 5.0
    soil = lab > 0
    first = np.argmax(soil, axis=0)
    labels = {}
    for i in np.unique(lab[soil]):
        rr, cc = np.nonzero(lab == i)
        z_hi = np.where(rr == first[cc], sky, top - rr * rh)
        g = shapely.union_all(shapely.box(x0 + cc * cw, top - (rr + 1) * rh, x0 + (cc + 1) * cw, z_hi))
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


def simplify_boundaries(polys, tol, x0, x1, zb):
    """Step 3: simplify the shared boundaries between layers only; ground surface and model frame stay exact."""
    g = shapely.coverage_simplify([p["poly"] for p in polys], tol, simplify_boundary=False)
    items = drop_frame_vertices([dict(p, poly=q) for p, q in zip(polys, g)], x0, x1, zb)
    assert shapely.coverage_is_valid([p["poly"] for p in items])
    return items


def n_vertices(polys):
    """Total number of vertices (exteriors + holes) of a list of shapely polygons."""
    return sum(len(q.exterior.coords) - 1 + sum(len(r.coords) - 1 for r in q.interiors) for q in polys)