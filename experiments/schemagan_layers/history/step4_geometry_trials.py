"""Trial-and-error: which layer geometries does D-Stability 2025.01 accept?

STATUS: HISTORY (development only, not the current method), step 4 (D-Stability). Trial and error: which layer geometries does D-Stability 2025.01 accept,
and why did two identical geometries give a different FoS? Lessons (hole-free layers, shared vertices,
no shared closing edge) are implemented in d_series_parser.schemagan_layers.dstability.
Output: local_data/history/step4_dstability_tests/geometry_trials/all_trials/
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # method modules + config
import os
import shutil
import traceback
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import LineString, Polygon, box
from shapely.ops import split

from geolib.geometry.one import Point
from geolib.models import DStabilityModel
from geolib.models.dstability.analysis import DStabilityBishopAnalysisMethod, DStabilityCircle
from geolib.soils import Soil
from config import DSTAB_CONSOLE, HISTORY

CONSOLE = DSTAB_CONSOLE
OUT = HISTORY / "step4_dstability_tests" / "geometry_trials" / "all_trials"
shutil.rmtree(OUT, ignore_errors=True)
OUT.mkdir(parents=True)


def soil(code, gamma, phi):
    s = Soil(name=code, code=code)
    s.soil_weight_parameters.saturated_weight.mean = gamma
    s.soil_weight_parameters.unsaturated_weight.mean = gamma
    s.mohr_coulomb_parameters.cohesion.mean = 2
    s.mohr_coulomb_parameters.friction_angle.mean = phi
    return s


def pts(poly, cw=True):
    p = shapely.geometry.polygon.orient(poly, sign=-1.0 if cw else 1.0)
    return [Point(x=round(x, 3), z=round(z, 3)) for x, z in list(p.exterior.coords)[:-1]]


def soil_mapping_ok(m, layers):
    """Check every stored layer got the soil we intended (matched by largest overlap)."""
    code_by_id = {s.Id: s.Code for s in m.soils.Soils}
    soil_by_layer = {sl.LayerId: code_by_id[sl.SoilId] for sl in m._get_soil_layers(0, 0).SoilLayers}
    bad = 0
    for L in m._get_geometry(0, 0).Layers:
        P = Polygon([(p.X, p.Z) for p in L.Points]).buffer(0)
        want = max(layers, key=lambda cl: cl[1].intersection(P).area)[0]
        bad += soil_by_layer[L.Id] != want
    return "soils OK" if bad == 0 else f"SOILS SWAPPED on {bad} layers"


def add_layer_direct(m, poly, code):
    """Add layer without GEOLib's connect-points step (we guarantee shared nodes ourselves)."""
    from geolib.models.dstability.internal import PersistableLayer, PersistablePoint
    layer = PersistableLayer(Id=str(m._get_next_id()), Label=code,
                             Points=[PersistablePoint(X=p.x, Z=p.z) for p in pts(poly)])
    m._get_geometry(0, 0).Layers.append(layer)
    m._get_soil_layers(0, 0).add_soillayer(layer_id=layer.Id, soil_id=m.soils.get_soil(code).Id)


def run(name, layers, cw=True, direct=False):
    m = DStabilityModel()
    for code, g, phi in (("A", 17, 30), ("B", 18, 25), ("C", 12, 15)):
        m.add_soil(soil(code, g, phi))
    m.set_model(DStabilityBishopAnalysisMethod(circle=DStabilityCircle(center=Point(x=27, z=6), radius=10)))
    try:
        for code, poly in layers:
            if direct:
                add_layer_direct(m, poly, code)
            else:
                m.add_layer(pts(poly, cw), code)
        check = soil_mapping_ok(m, layers)
        f = OUT / f"{name}.stix"
        m.serialize(f)
        m.set_meta_property("dstability_console_path", CONSOLE)
        m.execute(timeout_in_seconds=120)
        fos = m.get_result(0, 0).FactorOfSafety
        n_pts = [len(l.Points) for l in m._get_geometry(0, 0).Layers]
        print(f"{name:34s} OK   FoS={fos:.3f}  {check}  points per layer={n_pts}")
    except Exception as e:
        msg = str(e).replace("\n", " ")[:300]
        print(f"{name:34s} FAIL {type(e).__name__}: {msg}")


DOMAIN = Polygon([(0, -10), (50, -10), (50, -3), (30, -3), (20, 0), (0, 0)])
top, bot = box(0, -5, 50, 0).intersection(DOMAIN), box(0, -10, 50, -5)
lens = Polygon([(14, -3), (19, -4), (24, -3.2), (19, -2)])

run("T1_baseline", [("B", bot), ("A", top)])
run("T2_lens_overlapping_host", [("B", bot), ("A", top), ("C", lens)])
host = top.difference(lens)
pieces = list(split(host, LineString([(19, -6), (19, 1)])).geoms)
run("T3_host_split_around_lens", [("B", bot)] + [("A", p) for p in pieces] + [("C", lens)])
notch = Polygon([(5, 0), (7.5, -2), (10, 0)])
run("T4_lens_cut_into_surface", [("B", bot), ("A", top.difference(notch)), ("C", notch)])
top_extra = Polygon([(0, -5), (20, -5), (50, -5), (50, -3), (30, -3), (20, 0), (0, 0)])
run("T5_T_junction_extra_node", [("B", bot), ("A", top_extra)])
run("T6_counter_clockwise", [("B", bot), ("A", top)], cw=False)
run("T7_thin_layer_5cm", [("B", box(0, -10, 50, -5.05)), ("C", box(0, -5.05, 50, -5)), ("A", top)])
xs = np.arange(0, 50.01, 0.1)
step = np.round((-5 + 0.5 * np.sin(xs / 3)) / 0.25) * 0.25
stair = [(x, z) for x0, x1, z in zip(xs[:-1], xs[1:], step[:-1]) for x in (x0, x1)]
stair_top = Polygon(stair + [(50, -3), (30, -3), (20, 0), (0, 0)])
stair_bot = Polygon([(0, -10), (50, -10)] + stair[::-1])
run(f"T8_stair_{len(stair)}_pts", [("B", stair_bot), ("A", stair_top)])

# Direct insertion (no GEOLib connect step); inputs are noded so shared vertices coincide
noded = shapely.node(shapely.GeometryCollection([bot.exterior, *[p.exterior for p in pieces], lens.exterior]))
faces = list(shapely.ops.polygonize(noded.geoms))
direct_layers = [(max([("B", bot), ("C", lens)] + [("A", p) for p in pieces],
                      key=lambda cl: cl[1].intersection(f).area)[0], f) for f in faces]
run("T9_direct_noded_split_lens", direct_layers, direct=True)
run("T10_direct_T_junction_unnoded", [("B", bot), ("A", top_extra)], direct=True)
run("T11_direct_lens_overlapping", [("B", bot), ("A", top), ("C", lens)], direct=True)
