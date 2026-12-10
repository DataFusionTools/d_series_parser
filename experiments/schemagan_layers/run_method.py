"""The method: SchemaGAN IC matrix -> soil layers -> polygons -> D-Stability model, for every section.

  step 1  segmentation.py       IC matrix -> layers (smoothed region merging with a soft class barrier)
  step 2  ground_surface.py     layers -> polygons in real coordinates, top cut to the AHN ground line
  step 3  (this file)           simplify the boundaries between layers (surface and model edges untouched)
  step 4  dstability_export.py  hole-free, noded layers -> .stix -> Bishop calculation

Every step is saved to local_data/method/<section>/ (figures, csv, GeoJSON, .stix, report.txt).
Usage: python run_method.py [section filter, e.g. "O62,7"]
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
import pandas as pd
import shapely
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

import segmentation as seg
from config import DSTAB_CONSOLE, METHOD_OUT, SCHEMAGAN
from dstability_export import SOIL_PARAMS, build_stix, cut_lines, dstab_rings, node_faces
from ground_surface import DP_TOL, check_mask, clip_to_ground, drop_frame_vertices, ground_line, load_frame
from segmentation import COLORS, NAMES

SIMPLIFY_TOL = 0.6        # m, coverage_simplify tolerance for the boundaries between layers
SURFACE_STEP = 0.25       # m, resampling of the ground line for the D-Stability surface
# m per pixel (column width, row height) and m NAP of the top of row 0; set per section from the frame JSON
DX, DZ, Z_TOP = 1.0, 1.0, 0.0


def n_vertices(polys):
    return sum(len(q.exterior.coords) - 1 + sum(len(r.coords) - 1 for r in q.interiors) for q in polys)


def simplify(polys, tol, x1, zb):
    """Step 3: simplify the shared internal boundaries only; the AHN surface and the model frame stay exact."""
    g = shapely.coverage_simplify([p["poly"] for p in polys], tol, simplify_boundary=False)
    items = drop_frame_vertices([dict(p, poly=q) for p, q in zip(polys, g)], 0.0, x1, zb)
    assert shapely.coverage_is_valid([p["poly"] for p in items])
    return items


def polygonize_labels(lab, mat):
    """Pixel staircase polygons (only used to show the difference with step 2 in the zoom figure)."""
    polys = []
    for i in np.unique(lab[lab > 0]):
        rr, cc = np.nonzero(lab == i)
        g = shapely.coverage_union_all(shapely.box(cc * DX, Z_TOP - (rr + 1) * DZ, (cc + 1) * DX, Z_TOP - rr * DZ))
        polys.append(dict(label=int(i), cls=int(mat[lab == i][0]), poly=g))
    return polys


# ---------------------------------------------------------------- plotting / output helpers
def draw_polys(ax, items, edge="k", lw=0.6, fill=True):
    for p in items:
        g = p["poly"]
        if fill:
            ax.fill(*g.exterior.xy, color=COLORS[p["cls"] - 1], lw=0)
            for h in g.interiors:
                ax.fill(*h.xy, color="white", lw=0)
        ax.plot(*g.exterior.xy, color=edge, lw=lw)
        for h in g.interiors:
            ax.plot(*h.xy, color="red", lw=1.2)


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
def run(f, out_root=METHOD_OUT):
    global DX, DZ, Z_TOP
    name = os.path.basename(f).split("_schemagan")[0]
    out = out_root / name
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    ic, mask = seg.load(f)
    h, w = ic.shape
    fr, dist, elev = load_frame(name)
    DX, DZ, Z_TOP = fr["col_width_m"], fr["row_height_m"], fr["top_m_nap"]
    z_bot, x_right = Z_TOP - h * DZ, w * DX
    assert (fr["n_rows"], fr["n_cols"]) == (h, w)
    bad = check_mask(fr, dist, elev, mask)
    assert bad == 0, f"frame + AHN profile do not reproduce the mask ({bad} px differ)"
    line = ground_line(fr, dist, elev)
    report = [f"Section {name}   grid {h} x {w} px, 1 px = {DX:.3f} m wide x {DZ:.3f} m high, "
              f"x = 0..{x_right:.1f} m along the section, z = {z_bot:.2f}..{Z_TOP:.2f} m NAP",
              f"settings: dIC {seg.DIC}; smoothing {seg.SIGMA_X:g} x {seg.SIGMA_Z:g} px "
              f"(= {seg.SIGMA_X * DX:.2f} x {seg.SIGMA_Z * DZ:.2f} m); class barrier from {seg.BARRIER_PX} px "
              f"(= {seg.BARRIER_PX * DX * DZ:.1f} m2); min layer {seg.MIN_PX} px (= {seg.MIN_PX * DX * DZ:.1f} m2); "
              f"simplify {SIMPLIFY_TOL} m; surface Douglas-Peucker {DP_TOL} m",
              f"surface: AHN profile {fr['profile_csv']} ({len(dist)} points) -> {len(line)} vertices; "
              f"mask reproduced exactly from frame + profile"]

    # step 1: segmentation ------------------------------------------------------
    lab, mat = seg.segment(ic, mask)
    pd.DataFrame(seg.layer_stats(lab, ic, DX, DZ)).to_csv(out / "layer_statistics.csv", index=False)
    np.savetxt(out / "step1_layers.csv", lab, fmt="%d", delimiter=",")
    mean_ic = {int(i): float(ic[lab == i].mean()) for i in np.unique(lab[mask])}
    ext = (0, x_right, z_bot, Z_TOP)
    fig, axs = plt.subplots(2, 1, figsize=(16, 5.5))
    axs[0].imshow(ic, cmap="viridis_r", vmin=1, vmax=4.2, aspect="auto", extent=ext)
    finish(axs[0], f"{name}: SchemaGAN IC input", w)
    axs[1].imshow(np.ma.masked_where(~mask, np.where(mask, mat, 1) - 1), cmap=ListedColormap(COLORS), vmin=-0.5,
                  vmax=len(COLORS) - 0.5, aspect="auto", interpolation="nearest", extent=ext)
    for i in mean_ic:
        rr, cc = np.nonzero(lab == i)
        k = np.argmin((rr - rr.mean()) ** 2 + ((cc - cc.mean()) / 8) ** 2)
        axs[1].text((cc[k] + .5) * DX, Z_TOP - (rr[k] + .5) * DZ, str(i), fontsize=6, ha="center", va="center")
    finish(axs[1], f"Step 1  segmentation: {len(mean_ic)} layers (numbers = layer id)", w)
    legend(fig); fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(out / "step1_layers.png", dpi=110)
    plt.close(fig)
    report.append(f"step 1: {len(mean_ic)} layers; " +
                  ", ".join(f"{i}:{NAMES[int(mat[lab == i][0]) - 1].split()[0]}(IC {v:.2f})" for i, v in mean_ic.items()))

    # step 2: polygons in real coordinates, top = AHN ground line ------------------
    pix = polygonize_labels(lab, mat)
    raw, _, nstray = clip_to_ground(lab, mat, fr, line)
    raw = drop_frame_vertices(raw, 0.0, x_right, z_bot)
    holes = sum(len(p["poly"].interiors) for p in raw)
    nv = n_vertices([p["poly"] for p in raw])
    to_geojson(raw, out / "step2_polygons.geojson", lambda p: dict(mean_ic=round(mean_ic[p["label"]], 3)))
    fig, ax = plt.subplots(figsize=(16, 3.2))
    draw_polys(ax, raw)
    ax.plot(*line.T, color="red", lw=1.0)
    finish(ax, f"Step 2  polygons in real coordinates, top cut to the AHN ground line (red): {len(raw)} polygons, "
               f"{nv} vertices, {holes} lenses (red outline)", w)
    legend(fig); fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(out / "step2_polygons.png", dpi=110)
    plt.close(fig)
    report.append(f"step 2: {len(raw)} polygons, {nv} vertices, {holes} lenses; top cut/extended to the AHN line "
                  f"({nstray} stray pieces re-assigned)")

    # step 3: simplify internal boundaries ----------------------------------------
    simp = simplify(raw, SIMPLIFY_TOL, x_right, z_bot)
    n = n_vertices([p["poly"] for p in simp])
    to_geojson(simp, out / "step3_simplified.geojson")
    fig, ax = plt.subplots(figsize=(16, 3.2))
    draw_polys(ax, simp)
    finish(ax, f"Step 3  boundaries between layers simplified at {SIMPLIFY_TOL} m (surface and model edges "
               f"untouched): {n} vertices", w)
    legend(fig); fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(out / "step3_simplified.png", dpi=110)
    plt.close(fig)
    report.append(f"step 3: simplified at {SIMPLIFY_TOL} m -> {n} vertices")

    xs_c = line[np.argmax(line[:, 1]), 0]
    fig, axs = plt.subplots(3, 1, figsize=(14, 10.5), sharex=True)
    for ax, items, ttl in zip(axs, (pix, raw, simp), (
            "pixels: SchemaGAN mask staircase vs AHN ground line (red)",
            "step 2: top soil pixel of every column cut/extended to the AHN ground line",
            f"step 3: boundaries between layers simplified at {SIMPLIFY_TOL} m, AHN surface untouched")):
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

    # step 4: D-Stability ------------------------------------------------------------
    cuts = cut_lines(simp, DX, Z_TOP)
    faces = node_faces(simp, cuts)
    assert abs(sum(f["poly"].area for f in faces) - sum(p["poly"].area for p in simp)) < 1e-6
    rings = dstab_rings(faces)
    to_geojson(faces, out / "step4_dstability_layers.geojson")
    fig, ax = plt.subplots(figsize=(16, 3.4))
    draw_polys(ax, faces, lw=0.7)
    for c in cuts:
        ax.plot(*c.xy, color="red", lw=1.5, ls="--")
    for k, f in enumerate(faces):
        rp = f["poly"].representative_point()
        ax.text(rp.x, rp.y, str(k + 1), fontsize=6, ha="center", va="center")
    finish(ax, f"Step 4  D-Stability layers (no holes, shared vertices): {len(faces)} layers; "
               f"{len(cuts)} cut lines (red dashed) split the layers around lenses", w)
    legend(fig); fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(out / "step4_dstability_layers.png", dpi=110)
    plt.close(fig)

    xs = np.arange(0.0, x_right, SURFACE_STEP)
    r, grid, tang, (xc, xt) = build_stix(faces, rings, (xs, np.interp(xs, *line.T)), z_bot,
                                         out / "step4_model.stix", out / "step4_model_calculated.stix",
                                         DSTAB_CONSOLE)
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
    ax.plot(c.Center.X + c.Radius * np.cos(t), c.Center.Z + c.Radius * np.sin(t), "r-", lw=1.5)
    ax.plot(c.Center.X, c.Center.Z, "r+", ms=10)
    ax.set_aspect("equal")
    ax.set_xlim(max(0, xc - 40), min(x_right, max(xt, c.Center.X + c.Radius) + 40))
    ax.set_ylim(z_bot - 1, max(gz.max(), c.Center.Z) + 2)
    ax.set_title(f"Step 4  D-Stability Bishop brute force: FoS = {fos:.3f}  (centre {c.Center.X:.1f}, "
                 f"{c.Center.Z:.1f}, R = {c.Radius:.1f}); search grid = black dots; true scale", fontsize=9, loc="left")
    ax.tick_params(labelsize=7)
    legend(fig); fig.tight_layout(rect=(0, 0.06, 1, 1)); fig.savefig(out / "step4_result.png", dpi=110)
    plt.close(fig)
    report.append(f"step 4: {len(cuts)} cut lines -> {len(faces)} D-Stability layers; crest x={xc:.1f}, "
                  f"toe x={xt:.1f}; FoS = {fos:.3f}")
    report.append("provisional soils (gamma_unsat, gamma_sat, c, phi), dry model: " +
                  "; ".join(f"{NAMES[k - 1]} {v}" for k, v in SOIL_PARAMS.items()))
    (out / "report.txt").write_text("\n".join(report) + "\n")
    print("\n".join(report))
    return fos


if __name__ == "__main__":
    files = sorted(glob.glob(str(SCHEMAGAN / "*.csv")))
    if len(sys.argv) > 1:
        files = [f for f in files if sys.argv[1] in f]
    for f in files:
        run(f)
