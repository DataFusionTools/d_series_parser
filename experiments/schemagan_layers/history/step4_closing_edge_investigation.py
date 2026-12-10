"""Which difference between T3 and T9 makes D-Stability miss the lens?

STATUS: HISTORY (development only, not the current method), step 4 (D-Stability). Which difference between trials T3 and T9 makes D-Stability miss the
lens? Answer: a shared edge that is the implicit closing edge of both layers. The fix is
d_series_parser.schemagan_layers.dstability.dstab_rings(). Needs the output of step4_geometry_trials.py.
Output: local_data/history/step4_dstability_tests/closing_edge_investigation/
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # method modules + config
import zipfile, json
from pathlib import Path
from geolib.geometry.one import Point
from geolib.models import DStabilityModel
from geolib.models.dstability.analysis import DStabilityBishopAnalysisMethod, DStabilityCircle
from geolib.models.dstability.internal import PersistableLayer, PersistablePoint
from geolib.soils import Soil
from config import DSTAB_CONSOLE, HISTORY

CONSOLE = DSTAB_CONSOLE
OUT = HISTORY / "step4_dstability_tests" / "closing_edge_investigation"; OUT.mkdir(parents=True, exist_ok=True)

def soil(code, g, phi):
    s = Soil(name=code, code=code)
    s.soil_weight_parameters.saturated_weight.mean = g
    s.soil_weight_parameters.unsaturated_weight.mean = g
    s.mohr_coulomb_parameters.cohesion.mean = 2
    s.mohr_coulomb_parameters.friction_angle.mean = phi
    return s

def layers_from(stix):
    g = json.loads(zipfile.ZipFile(stix).read("geometries/geometry.json"))["Layers"]
    sl = {d["LayerId"]: d["SoilId"] for d in json.loads(zipfile.ZipFile(stix).read("soillayers/soillayers.json"))["SoilLayers"]}
    code = {"16": "A", "17": "B", "18": "C"}
    return [(code[sl[L["Id"]]], [(p["X"], p["Z"]) for p in L["Points"]]) for L in g]

def rot(pts, start):
    i = pts.index(start); return pts[i:] + pts[:i]

def run(name, layers):
    m = DStabilityModel()
    for c, g, phi in (("A", 17, 30), ("B", 18, 25), ("C", 12, 15)):
        m.add_soil(soil(c, g, phi))
    m.set_model(DStabilityBishopAnalysisMethod(circle=DStabilityCircle(center=Point(x=27, z=6), radius=10)))
    for c, pts in layers:
        L = PersistableLayer(Id=str(m._get_next_id()), Label=c, Points=[PersistablePoint(X=x, Z=z) for x, z in pts])
        m._get_geometry(0, 0).Layers.append(L)
        m._get_soil_layers(0, 0).add_soillayer(layer_id=L.Id, soil_id=m.soils.get_soil(c).Id)
    m.serialize(OUT / f"{name}.stix")
    m.set_meta_property("dstability_console_path", CONSOLE)
    m.execute(timeout_in_seconds=120)
    r = m.get_result(0, 0)
    print(f"{name:45s} FoS={r.FactorOfSafety:.4f}")

T3 = layers_from(HISTORY / "step4_dstability_tests" / "geometry_trials" / "all_trials" / "T3_host_split_around_lens.stix")
T9 = layers_from(HISTORY / "step4_dstability_tests" / "geometry_trials" / "all_trials" / "T9_direct_noded_split_lens.stix")
run("V0_T3_replayed_direct", T3)
run("V0_T9_replayed_direct", T9)
# swap A-left / A-right order in T3
run("V1_T3_layer_order_like_T9", [T3[0], T3[2], T3[1], T3[3]])
# T3 but lens rotated to T9's start vertex
run("V2_T3_lens_start_like_T9", T3[:3] + [("C", rot(T3[3][1], (14.0, -3.0)))])
# T3 but A-right rotated to T9's start vertex
run("V3_T3_Aright_start_like_T9", [T3[0], T3[1], ("A", rot(T3[2][1], (50.0, -5.0))), T3[3]])
# T9 but lens rotated to T3's start
run("V4_T9_lens_start_like_T3", T9[:3] + [("C", rot(T9[3][1], (19.0, -4.0)))])
# T9 but A-right rotated to T3's start
run("V5_T9_Aright_start_like_T3", [T9[0], ("A", rot(T9[1][1], (24.0, -3.2))), T9[2], T9[3]])
