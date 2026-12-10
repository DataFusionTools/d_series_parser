"""Simplification tolerance: 0.3 / 0.6 / 1.2 m on the internal layer boundaries.

STATUS: HISTORY (development only, not the current method), step 3 (simplification). Comparison behind the method's SIMPLIFY_TOL = 0.6 m (d_series_parser.schemagan_layers.geometry):
0.6 m (about two pixel widths) was chosen as the compromise between detail and vertex count, by\nvisual judgement. Needs the method output (run_method.py).
Output: local_data/history/step3_simplification_alternatives/tolerance_comparison/
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # method modules + config

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shapely

from config import HISTORY, METHOD_OUT
from run_method import draw_polys, legend, n_vertices, simplify, to_geojson
from segmentation import NAMES

TOLS = (0.3, 0.6, 1.2)
OUT = HISTORY / "step3_simplification_alternatives" / "tolerance_comparison"


def read_polygons(path):
    feats = json.loads(Path(path).read_text())["features"]
    return [dict(label=f["properties"]["label"], cls=NAMES.index(f["properties"]["soil_class"]) + 1,
                 poly=shapely.geometry.shape(f["geometry"])) for f in feats]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = ["section,tolerance_m,vertices"]
    for d in sorted(p for p in METHOD_OUT.iterdir() if p.is_dir()):
        raw = read_polygons(d / "step2_polygons.geojson")
        x0, zb, x1, zt = shapely.union_all([p["poly"] for p in raw]).bounds
        rows.append(f"\"{d.name}\",none (step 2),{n_vertices([p['poly'] for p in raw])}")
        fig, axs = plt.subplots(len(TOLS), 1, figsize=(16, 3.0 * len(TOLS)), sharex=True)
        for ax, tol in zip(axs, TOLS):
            simp = simplify(raw, tol, x1, zb)
            n = n_vertices([p["poly"] for p in simp])
            rows.append(f"\"{d.name}\",{tol},{n}")
            to_geojson(simp, OUT / f"{d.name}_tol{tol}.geojson")
            draw_polys(ax, simp)
            used = "  (used by the method)" if tol == 0.6 else ""
            ax.set_title(f"tolerance {tol} m: {n} vertices{used}", fontsize=9, loc="left")
            ax.set_xlim(x0, x1); ax.set_ylim(zb - 0.5, zt + 0.5)
            ax.set_ylabel("m NAP", fontsize=8); ax.tick_params(labelsize=7)
        axs[-1].set_xlabel("distance along section (m)", fontsize=8)
        fig.suptitle(f"{d.name}: simplification of the boundaries between layers", fontsize=10)
        legend(fig); fig.tight_layout(rect=(0, 0.04, 1, 1))
        fig.savefig(OUT / f"{d.name}_tolerances.png", dpi=110)
        plt.close(fig)
    (OUT / "vertices.csv").write_text("\n".join(rows) + "\n")
    print("\n".join(rows))


if __name__ == "__main__":
    main()
