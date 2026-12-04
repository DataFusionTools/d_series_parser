"""SchemaGAN IC matrix -> soil layers -> polygons -> D-Stability, saving every step to local_data/pipeline_<METHOD>_AHN/<section>/.

STATUS: ADOPTED.
Main pipeline. Run with METHOD=Bcoarse (the chosen settings, default). METHOD=E / E2 and SMOOTH=C1 only reproduce rejected options for comparison.
"""
import glob
import json
import os
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import shapely
from matplotlib.patches import Patch
from shapely.geometry import LineString, Polygon, box

from compare_segmentation import load, region_merge
from e2 import region_merge_e2
from surface_ahn import DP_TOL, check_mask, clip_to_ground, drop_frame_vertices, ground_line, load_frame
from vote import CLASSES, two_stage
from config import LOCAL_DATA, DSTAB_CONSOLE

METHOD = os.environ.get("METHOD", "Bcoarse")
SMOOTH = os.environ.get("SMOOTH", "")      # "C1": bounded Chaikin on internal boundaries after step 3
SEGMENT = {"E": lambda ic, mask: region_merge(ic, mask, 0.3),
           "E2": lambda ic, mask: region_merge_e2(ic, mask, 0.3, cross_dic=0.0, min_px=40)}
# variants that come out of layers_lib.segment already final (no two_stage)
LAYERS_LIB = {"Bcoarse": dict(min_px=120, min_barrier=150, sigma_x=3, sigma_z=0.5)}
DATA = str(LOCAL_DATA / "schemagan")
ROOT = (LOCAL_DATA / f"pipeline_{METHOD}{'_' + SMOOTH if SMOOTH else ''}_AHN")
CONSOLE = DSTAB_CONSOLE
# m per pixel (column width, row height) and m NAP of the top of row 0; set per section from the frame JSON
DX, DZ, Z_TOP = 1.0, 1.0, 0.0
TOLERANCES = (0.3, 0.6, 1.2)           # coverage_simplify tolerances to compare (m); 0.6 m ~ the old 2 px
TOL = 0.6                              # tolerance used downstream
COLORS = [c[2] for c in CLASSES]
NAMES = [c[0] for c in CLASSES]
# provisional soil parameters per class: (gamma_unsat, gamma_sat, cohesion, phi)
SOIL_PARAMS = {1: (19, 21, 0.0, 32.5), 2: (18, 20, 0.0, 30.0), 3: (17, 19, 2.0, 27.5),
               4: (16, 17, 5.0, 22.5), 5: (14, 14, 3.0, 20.0), 6: (11, 11, 2.0, 15.0)}


# ---------------------------------------------------------------- step 2: raster -> polygons
def polygonize_labels(lab, mat):
    """One polygon per label; every grid vertex on a boundary is kept so neighbours share vertices."""
    polys = []
    for i in np.unique(lab[lab > 0]):
        rr, cc = np.nonzero(lab == i)
        boxes = shapely.box(cc * DX, Z_TOP - (rr + 1) * DZ, (cc + 1) * DX, Z_TOP - rr * DZ)
        g = shapely.coverage_union_all(boxes)
        g = shapely.segmentize(g, min(DX, DZ))
        assert g.geom_type == "Polygon", (i, g.geom_type)
        polys.append(dict(label=int(i), cls=int(mat[lab == i][0]), poly=g))
    return polys


# ---------------------------------------------------------------- step 4: holes -> cut lines -> noded faces
def cut_lines(polys):
    cuts = []
    for p in polys:
        g = p["poly"]
        for ring in g.interiors:
            hole = Polygon(ring)
            x = np.floor(hole.centroid.x / DX) * DX + DX / 2   # half-pixel: never on an existing vertex
            line = LineString([(x, Z_TOP + 100), (x, Z_TOP - 1000)])
            for seg in getattr(line.intersection(g), "geoms", [line.intersection(g)]):
                if seg.length > 0 and seg.distance(ring) < 1e-9:
                    cuts.append(seg)
    return cuts


def node_faces(polys, cuts):
    rings = [r for p in polys for r in [p["poly"].exterior, *p["poly"].interiors]]
    noded = shapely.node(shapely.GeometryCollection(rings + cuts))
    faces = list(shapely.polygonize(list(noded.geoms)).geoms)
    out = []
    for f in faces:
        rp = f.representative_point()
        owner = [p for p in polys if p["poly"].contains(rp)]
        if not owner:          # face that fills a hole of nothing (shouldn't happen)
            continue
        assert len(f.interiors) == 0, "face still has a hole"
        out.append(dict(label=owner[0]["label"], cls=owner[0]["cls"], poly=f))
    return out


def dstab_rings(faces):
    """Clockwise, open rings; rotate start so no shared edge is the closing edge of two layers."""
    used, rings = set(), []
    edge_count = {}
    cw = [list(shapely.geometry.polygon.orient(f["poly"], sign=-1.0).exterior.coords)[:-1] for f in faces]
    cw = [[(round(x, 6), round(z, 6)) for x, z in r] for r in cw]
    for r in cw:
        for a, b in zip(r, r[1:] + r[:1]):
            k = frozenset((a, b))
            edge_count[k] = edge_count.get(k, 0) + 1
    for r in cw:
        n = len(r)
        # closing edge for start i is (r[i-1], r[i]); prefer an edge on the outer boundary, else unused
        options = sorted(range(n), key=lambda i: (edge_count[frozenset((r[i - 1], r[i]))] > 1,
                                                  frozenset((r[i - 1], r[i])) in used))
        i = options[0]
        assert frozenset((r[i - 1], r[i])) not in used
        used.add(frozenset((r[i - 1], r[i])))
        rings.append(r[i:] + r[:i])
    return rings


# ---------------------------------------------------------------- D-Stability
def build_stix(faces, rings, surface, z_bottom, path_in, path_out):
    from geolib.geometry.one import Point
    from geolib.models import DStabilityModel
    from geolib.models.dstability.analysis import (DStabilityBishopBruteForceAnalysisMethod,
                                                   DStabilitySearchGrid, DStabilitySlipPlaneConstraints)
    from geolib.models.dstability.internal import (PersistableLayer, PersistablePoint,
                                                   PersistableShadingTypeEnum as Sh,
                                                   PersistableSoilVisualization)
    SHADING = {1: Sh.DOT_A, 2: Sh.DOT_B, 3: Sh.DOT_C, 4: Sh.DIAGONAL_A, 5: Sh.DIAGONAL_B, 6: Sh.HORIZONTAL_A}
    from geolib.soils import Soil

    m = DStabilityModel()
    for k, (gu, gs, c, phi) in SOIL_PARAMS.items():
        s = Soil(name=NAMES[k - 1], code=f"SBT_{NAMES[k - 1].split()[0]}")
        s.soil_weight_parameters.unsaturated_weight.mean = gu
        s.soil_weight_parameters.saturated_weight.mean = gs
        s.mohr_coulomb_parameters.cohesion.mean = c
        s.mohr_coulomb_parameters.friction_angle.mean = phi
        sid = m.add_soil(s)
        # GEOLib leaves soilvisualizations empty; the Console then paints every soil the same yellow
        m.datastructure.soilvisualizations.SoilVisualizations.append(PersistableSoilVisualization(
            SoilId=sid, Color="#FF" + COLORS[k - 1].lstrip("#").upper(),
            PersistableShadingType=SHADING[k]))
    for f, r in zip(faces, rings):
        L = PersistableLayer(Id=str(m._get_next_id()), Label=f"E{f['label']}_{NAMES[f['cls'] - 1].split()[0]}",
                             Points=[PersistablePoint(X=x, Z=z) for x, z in r])
        m._get_geometry(0, 0).Layers.append(L)
        m._get_soil_layers(0, 0).add_soillayer(layer_id=L.Id,
                                               soil_id=m.soils.get_soil(f"SBT_{NAMES[f['cls'] - 1].split()[0]}").Id)

    # slip-circle search above the right-hand slope: crest -> toe
    xs, zs = surface
    crest_i = int(np.argmax(zs))
    right = zs[crest_i:]
    toe_level = np.median(zs[len(zs) // 2:])
    toe_i = crest_i + int(np.argmax(right <= toe_level + 0.5))
    x_crest, x_toe, z_crest = xs[crest_i], xs[toe_i], zs[crest_i]
    nx, nz = 30, 25
    grid = dict(x0=x_crest, z0=z_crest + 1, space=max((x_toe - x_crest) / nx, 1.0), nx=nx, nz=nz)
    # tangent lines between just above the model bottom and 1 m below the toe
    t_bot, t_top, nt = z_bottom + 0.5, toe_level - 1.0, 12
    tang = dict(bottom=t_bot, n=nt, space=round((t_top - t_bot) / (nt - 1), 3))
    m.set_model(DStabilityBishopBruteForceAnalysisMethod(
        search_grid=DStabilitySearchGrid(bottom_left=Point(x=grid["x0"], z=grid["z0"]),
                                         number_of_points_in_x=nx, number_of_points_in_z=nz,
                                         space=grid["space"]),
        slip_plane_constraints=DStabilitySlipPlaneConstraints(
            is_size_constraints_enabled=True, minimum_slip_plane_depth=1.5, minimum_slip_plane_length=5.0),
        bottom_tangent_line_z=tang["bottom"], number_of_tangent_lines=tang["n"],
        space_tangent_lines=tang["space"]))
    m.serialize(path_in)
    m.serialize(path_out)
    m.set_meta_property("dstability_console_path", CONSOLE)
    m.execute(timeout_in_seconds=600)
    r = m.get_result(0, 0)
    return r, grid, tang, (x_crest, x_toe)


# ---------------------------------------------------------------- plotting helpers
def draw_polys(ax, items, edge="k", lw=0.6, fill=True, label_ids=False):
    for p in items:
        g = p["poly"]
        if fill:
            ax.fill(*g.exterior.xy, color=COLORS[p["cls"] - 1], lw=0)
            for h in g.interiors:
                ax.fill(*h.xy, color="white", lw=0)
        ax.plot(*g.exterior.xy, color=edge, lw=lw)
        for h in g.interiors:
            ax.plot(*h.xy, color="red", lw=1.2)
        if label_ids:
            rp = g.representative_point()
            ax.text(rp.x, rp.y, str(label_ids[id(p)]), fontsize=6, ha="center", va="center")


def finish(ax, title, nx):
    ax.set_title(title, fontsize=9, loc="left")
    ax.set_xlim(0, nx * DX); ax.set_ylim(Z_TOP - 32 * DZ - 1, Z_TOP + 1)
    ax.set_xlabel("x (m)", fontsize=8); ax.set_ylabel("z (m)", fontsize=8)
    ax.tick_params(labelsize=7)


def legend(fig):
    fig.legend(handles=[Patch(color=c, label=n) for c, n in zip(COLORS, NAMES)], loc="lower center",
               ncol=len(NAMES), fontsize=8, frameon=False)


def to_geojson(items, path, extra=None):
    feats = []
    for k, p in enumerate(items):
        props = dict(id=k, label=p["label"], soil_class=NAMES[p["cls"] - 1], area_m2=round(p["poly"].area, 2),
                     n_vertices=len(p["poly"].exterior.coords) - 1, n_holes=len(p["poly"].interiors))
        if extra:
            props.update(extra(p))
        feats.append(dict(type="Feature", properties=props, geometry=json.loads(shapely.to_geojson(p["poly"]))))
    Path(path).write_text(json.dumps(dict(type="FeatureCollection", features=feats), indent=1))


# ---------------------------------------------------------------- main
def run(f):
    global DX, DZ, Z_TOP
    name = os.path.basename(f).split("_schemagan")[0]
    out = ROOT / name
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    ic, mask = load(f)
    h, w = ic.shape
    fr, dist, elev = load_frame(name)
    DX, DZ, Z_TOP = fr["col_width_m"], fr["row_height_m"], fr["top_m_nap"]
    assert (fr["n_rows"], fr["n_cols"]) == (h, w)
    bad = check_mask(fr, dist, elev, mask)
    assert bad == 0, f"frame + AHN profile do not reproduce the mask ({bad} px differ)"
    line = ground_line(fr, dist, elev)
    if METHOD in LAYERS_LIB:
        from layers_lib import class_barrier, layer_stats, segment
        kw = dict(LAYERS_LIB[METHOD])
        kw["barrier"] = class_barrier(kw.pop("min_barrier"), 0.0)
        lab, mat = segment(ic, mask, **kw)
        import pandas as pd
        pd.DataFrame(layer_stats(lab, ic, DX, DZ)).to_csv(out / "layer_statistics.csv", index=False)
    else:
        lab, mat = two_stage(SEGMENT[METHOD](ic, mask), ic, mask)
    cls = np.where(mask, mat, 0)
    mean_ic = {int(i): float(ic[lab == i].mean()) for i in np.unique(lab[mask])}
    report = [f"Section {name}   grid {h} x {w} px, 1 px = {DX:.3f} m wide x {DZ:.3f} m high, "
              f"x = 0..{w * DX:.1f} m along the section, z = {Z_TOP - h * DZ:.2f}..{Z_TOP:.2f} m NAP",
              f"surface: AHN profile {fr['profile_csv']} ({len(dist)} points), Douglas-Peucker {DP_TOL} m "
              f"-> {len(line)} vertices; mask reproduced exactly from frame + profile"]

    # step 1 ------------------------------------------------------------------
    np.savetxt(out / "step1_E_labels.csv", lab, fmt="%d", delimiter=",")
    fig, axs = plt.subplots(2, 1, figsize=(16, 5.5))
    axs[0].imshow(ic, cmap="viridis_r", vmin=1, vmax=4.2, aspect="auto",
                  extent=(0, w * DX, Z_TOP - h * DZ, Z_TOP))
    finish(axs[0], f"{name}: SchemaGAN IC input", w)
    from matplotlib.colors import ListedColormap
    axs[1].imshow(np.ma.masked_where(~mask, cls - 1), cmap=ListedColormap(COLORS), vmin=-0.5,
                  vmax=len(COLORS) - 0.5, aspect="auto", interpolation="nearest",
                  extent=(0, w * DX, Z_TOP - h * DZ, Z_TOP))
    for i in np.unique(lab[mask]):
        rr, cc = np.nonzero(lab == i)
        k = np.argmin((rr - rr.mean()) ** 2 + ((cc - cc.mean()) / 8) ** 2)
        axs[1].text((cc[k] + .5) * DX, Z_TOP - (rr[k] + .5) * DZ, str(i), fontsize=6, ha="center", va="center")
    finish(axs[1], f"Step 1  option {METHOD} label raster: {len(mean_ic)} regions (numbers = region id)", w)
    legend(fig); fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(out / "step1_E_labels.png", dpi=110)
    plt.close(fig)
    report.append(f"step 1: {len(mean_ic)} regions; " +
                  ", ".join(f"{i}:{NAMES[int(mat[lab == i][0]) - 1].split()[0]}(IC {v:.2f})" for i, v in mean_ic.items()))

    # step 2 ------------------------------------------------------------------
    pix = polygonize_labels(lab, mat)                      # pixel staircase, only for comparison plots
    raw, ground, nstray = clip_to_ground(lab, mat, fr, line)
    raw = drop_frame_vertices(raw, 0.0, w * DX, Z_TOP - h * DZ)
    nv = sum(len(p["poly"].exterior.coords) - 1 + sum(len(r.coords) - 1 for r in p["poly"].interiors) for p in raw)
    to_geojson(raw, out / "step2_raw_polygons.geojson", lambda p: dict(mean_ic=round(mean_ic[p["label"]], 3)))
    holes = sum(len(p["poly"].interiors) for p in raw)
    fig, ax = plt.subplots(figsize=(16, 3.2))
    draw_polys(ax, raw)
    ax.plot(*line.T, color="red", lw=1.0)
    finish(ax, f"Step 2  raw polygons clipped to the AHN surface (red): {len(raw)} polygons, {nv} vertices, "
               f"{holes} holes (red)", w)
    legend(fig); fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(out / "step2_raw_polygons.png", dpi=110)
    plt.close(fig)
    report.append(f"step 2: {len(raw)} polygons, {nv} vertices, {holes} holes; top cut/extended to the AHN line"
                  f" ({nstray} stray pieces re-assigned)")

    # step 3 ------------------------------------------------------------------
    fig, axs = plt.subplots(len(TOLERANCES), 1, figsize=(16, 3 * len(TOLERANCES)))
    simp = None
    for ax, tol in zip(axs, TOLERANCES):
        g = shapely.coverage_simplify([p["poly"] for p in raw], tol, simplify_boundary=False)
        items = drop_frame_vertices([dict(p, poly=q) for p, q in zip(raw, g)], 0.0, w * DX, Z_TOP - h * DZ)
        g = [p["poly"] for p in items]
        assert shapely.coverage_is_valid(g)
        n = sum(len(q.exterior.coords) - 1 + sum(len(r.coords) - 1 for r in q.interiors) for q in g)
        # area-weighted fraction of pixels whose class differs from the polygon it falls in
        draw_polys(ax, items)
        finish(ax, f"Step 3  coverage_simplify of the internal boundaries, tolerance = {tol} m "
                   f"(surface and frame fixed): {n} vertices"
                   f"{'   <- used downstream' if tol == TOL else ''}", w)
        to_geojson(items, out / f"step3_simplified_tol{tol:g}.geojson")
        report.append(f"step 3: tol {tol:g} m -> {n} vertices")
        if tol == TOL:
            simp = items
    legend(fig); fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(out / "step3_simplified.png", dpi=110)
    plt.close(fig)

    # crest zoom at true scale: what happens to the surface between pixels, step 2 and step 3
    xs_c = line[np.argmax(line[:, 1]), 0]
    fig, axs = plt.subplots(3, 1, figsize=(14, 10.5), sharex=True)
    for ax, items, ttl in zip(axs, (pix, raw, simp), (
            "pixel polygons (SchemaGAN mask staircase) vs AHN surface (red)",
            "step 2: top soil pixel of every column cut/extended to the AHN line",
            f"step 3: internal boundaries simplified at {TOL} m, AHN surface untouched (= D-Stability geometry)")):
        draw_polys(ax, items, lw=0.6)
        ax.plot(*line.T, "r-", lw=1.0)
        ax.set_aspect("equal")
        ax.set_xlim(xs_c - 25, xs_c + 25)
        sel = (line[:, 0] > xs_c - 25) & (line[:, 0] < xs_c + 25)
        ax.set_ylim(line[sel, 1].min() - 4, line[sel, 1].max() + 0.8)
        ax.set_title(ttl, fontsize=9, loc="left"); ax.set_ylabel("m NAP", fontsize=8); ax.tick_params(labelsize=7)
    axs[-1].set_xlabel("distance along section (m)", fontsize=8)
    fig.suptitle(f"{name}: crest zoom, true scale (1:1)", fontsize=10)
    fig.tight_layout(); fig.savefig(out / "step3_surface_zoom.png", dpi=110)
    plt.close(fig)
    if SMOOTH == "C1":
        from c_smoothing import smooth_edges
        smooth, reduced = smooth_edges(simp)
        g = shapely.coverage_simplify([p["poly"] for p in smooth], 0.2, simplify_boundary=False)
        assert shapely.coverage_is_valid(g)
        simp = [dict(p, poly=q) for p, q in zip(smooth, g)]
        n = sum(len(q.exterior.coords) - 1 + sum(len(r.coords) - 1 for r in q.interiors) for q in g)
        fig, ax = plt.subplots(figsize=(16, 3.2))
        draw_polys(ax, simp)
        finish(ax, f"Step 3b  C1 smoothing of internal boundaries (bounded Chaikin, 3 iter, max 3 m/corner, "
                   f"then 0.2 m cleanup): {n} vertices", w)
        legend(fig); fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(out / "step3b_smoothed.png", dpi=110)
        plt.close(fig)
        to_geojson(simp, out / "step3b_smoothed.geojson")
        report.append(f"step 3b: C1 smoothing -> {n} vertices ({reduced} arcs needed less smoothing)")

    # step 4 ------------------------------------------------------------------
    cuts = cut_lines(simp)
    faces = node_faces(simp, cuts)
    assert abs(sum(f["poly"].area for f in faces) - sum(p["poly"].area for p in simp)) < 1e-6
    rings = dstab_rings(faces)
    fig, ax = plt.subplots(figsize=(16, 3.4))
    draw_polys(ax, faces, lw=0.7)
    for c in cuts:
        ax.plot(*c.xy, color="red", lw=1.5, ls="--")
    for k, f in enumerate(faces):
        rp = f["poly"].representative_point()
        ax.text(rp.x, rp.y, str(k + 1), fontsize=6, ha="center", va="center")
    finish(ax, f"Step 4  hole-free, noded D-Stability layers: {len(faces)} layers "
               f"({len(cuts)} cut lines, red dashed, split hosts around lenses)", w)
    legend(fig); fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(out / "step4_dstability_layers.png", dpi=110)
    plt.close(fig)
    to_geojson(faces, out / "step4_dstability_layers.geojson")
    report.append(f"step 4: {len(cuts)} cut lines -> {len(faces)} layers")

    # step 5/6 ----------------------------------------------------------------
    xs = np.arange(0.0, w * DX, 0.25)
    surface = (xs, np.interp(xs, *line.T))
    r, grid, tang, (xc, xt) = build_stix(faces, rings, surface, Z_TOP - h * DZ, out / "step5_model_not_calculated.stix",
                                       out / "step6_model_calculated.stix")
    fos = r.FactorOfSafety
    fig, ax = plt.subplots(figsize=(16, 4.5))
    draw_polys(ax, faces, lw=0.5)
    gx = grid["x0"] + np.arange(grid["nx"]) * grid["space"]
    gz = grid["z0"] + np.arange(grid["nz"]) * grid["space"]
    X, Z = np.meshgrid(gx, gz)
    ax.plot(X.ravel(), Z.ravel(), "k.", ms=2)
    for k in range(tang["n"]):
        ax.axhline(tang["bottom"] + k * tang["space"], color="gray", lw=0.3, ls=":")
    c = r.Circle
    t = np.linspace(0, 2 * np.pi, 400)
    cx, cz = c.Center.X + c.Radius * np.cos(t), c.Center.Z + c.Radius * np.sin(t)
    ax.plot(cx, cz, "r-", lw=1.5)
    ax.plot(c.Center.X, c.Center.Z, "r+", ms=10)
    ax.set_aspect("equal")
    ax.set_xlim(max(0, xc - 40), min(w * DX, max(xt, c.Center.X + c.Radius) + 40))
    ax.set_ylim(Z_TOP - h * DZ - 1, max(gz.max(), c.Center.Z) + 2)
    ax.set_title(f"Step 6  D-Stability Bishop brute force: FoS = {fos:.3f}  (centre {c.Center.X:.1f}, "
                 f"{c.Center.Z:.1f}, R = {c.Radius:.1f}); search grid = black dots; true scale", fontsize=9, loc="left")
    ax.tick_params(labelsize=7)
    legend(fig); fig.tight_layout(rect=(0, 0.06, 1, 1)); fig.savefig(out / "step6_result.png", dpi=110)
    plt.close(fig)
    report.append(f"step 5/6: {len(rings)} layers in D-Stability; crest x={xc:.1f}, toe x={xt:.1f}; "
                  f"FoS = {fos:.3f}")
    report.append("provisional soils (gamma_unsat, gamma_sat, c, phi): " +
                  "; ".join(f"{NAMES[k - 1]} {v}" for k, v in SOIL_PARAMS.items()))
    (out / "report.txt").write_text("\n".join(report) + "\n")
    print("\n".join(report))


if __name__ == "__main__":
    files = sorted(glob.glob(os.path.join(DATA, "*.csv")))
    if len(sys.argv) > 1:
        files = [f for f in files if sys.argv[1] in f]
    for f in files:
        run(f)
