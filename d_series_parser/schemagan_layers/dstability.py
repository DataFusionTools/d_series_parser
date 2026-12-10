"""Step 4: simplified layer polygons -> valid D-Stability model (.stix) -> optional Bishop calculation.

D-Stability needs layers without holes whose shared boundaries have the same vertices on both sides, and it
ignores a layer whose closing edge (last point -> first point) is shared with another layer. Hence:
  cut_lines + node_faces: split every layer that contains a lens so that no polygon has a hole
  dstab_rings: clockwise rings, each starting so that its closing edge is not shared
"""
import os
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import LineString, Polygon

from .segmentation import COLORS, NAMES

# provisional soil parameters per class (1 = sand ... 6 = peat): (gamma_unsat, gamma_sat, cohesion, phi)
SOIL_PARAMS = {1: (19, 21, 0.0, 32.5), 2: (18, 20, 0.0, 30.0), 3: (17, 19, 2.0, 27.5),
               4: (16, 17, 5.0, 22.5), 5: (14, 14, 3.0, 20.0), 6: (11, 11, 2.0, 15.0)}
GRID_NX, GRID_NZ = 30, 25          # slip-circle centres: search grid above the crest -> toe slope
N_TANGENT = 12                     # tangent lines between model bottom + 0.5 m and 1 m below the toe
MIN_SLIP_DEPTH, MIN_SLIP_LENGTH = 1.5, 5.0
DEFAULT_CONSOLE = Path(os.environ.get(
    "DSTABILITY_CONSOLE", r"C:\Program Files\Deltares\D-GEO Suite\D-Stability 2025.01\bin\D-Stability Console.exe"))


def soil_code(cls):
    return f"SBT_{NAMES[cls - 1].split()[0]}"


def cut_lines(polys, dx, z_top, x0=0.0):
    """Vertical cut lines through the layers that contain a lens (hole), at a half column off the pixel grid."""
    cuts = []
    for p in polys:
        g = p["poly"]
        for ring in g.interiors:
            hole = Polygon(ring)
            x = x0 + np.floor((hole.centroid.x - x0) / dx) * dx + dx / 2
            line = LineString([(x, z_top + 100), (x, z_top - 1000)])
            for seg in getattr(line.intersection(g), "geoms", [line.intersection(g)]):
                if seg.length > 0 and seg.distance(ring) < 1e-9:
                    cuts.append(seg)
    return cuts


def node_faces(polys, cuts):
    """Node all layer boundaries + cut lines and rebuild hole-free faces, each keeping its layer's class."""
    rings = [r for p in polys for r in [p["poly"].exterior, *p["poly"].interiors]]
    noded = shapely.node(shapely.GeometryCollection(rings + cuts))
    out = []
    for f in shapely.polygonize(list(noded.geoms)).geoms:
        rp = f.representative_point()
        owner = [p for p in polys if p["poly"].contains(rp)]
        if not owner:
            continue
        assert len(f.interiors) == 0, "face still has a hole"
        out.append(dict(label=owner[0]["label"], cls=owner[0]["cls"], poly=f))
    return out


def dstab_rings(faces):
    """Clockwise, open rings; rotate start so no shared edge is the closing edge of two layers."""
    used, rings, edge_count = set(), [], {}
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


def search_settings(surface, z_bottom):
    """Bishop search grid and tangent lines for a slope on the RIGHT of the crest (crest -> toe).

    Returns (grid dict, tangent dict, (x_crest, x_toe))."""
    xs, zs = surface
    crest_i = int(np.argmax(zs))
    toe_level = np.median(zs[len(zs) // 2:])
    toe_i = crest_i + int(np.argmax(zs[crest_i:] <= toe_level + 0.5))
    x_crest, x_toe, z_crest = xs[crest_i], xs[toe_i], zs[crest_i]
    grid = dict(x0=x_crest, z0=z_crest + 1, space=max((x_toe - x_crest) / GRID_NX, 1.0), nx=GRID_NX, nz=GRID_NZ)
    t_bot, t_top = z_bottom + 0.5, toe_level - 1.0
    tang = dict(bottom=t_bot, n=N_TANGENT, space=round((t_top - t_bot) / (N_TANGENT - 1), 3))
    return grid, tang, (x_crest, x_toe)


def build_model(faces, rings, surface, z_bottom, soil_params=None):
    """GEOLib D-Stability model: one soil per class, one layer per face, Bishop brute-force search.

    soil_params: {class 1..6: (gamma_unsat, gamma_sat, cohesion, phi)}; default SOIL_PARAMS (provisional).
    Returns (model, grid, tangent, (x_crest, x_toe))."""
    from geolib.geometry.one import Point
    from geolib.models import DStabilityModel
    from geolib.models.dstability.analysis import (DStabilityBishopBruteForceAnalysisMethod,
                                                   DStabilitySearchGrid, DStabilitySlipPlaneConstraints)
    from geolib.models.dstability.internal import (PersistableLayer, PersistablePoint,
                                                   PersistableShadingTypeEnum as Sh,
                                                   PersistableSoilVisualization)
    from geolib.soils import Soil
    shading = {1: Sh.DOT_A, 2: Sh.DOT_B, 3: Sh.DOT_C, 4: Sh.DIAGONAL_A, 5: Sh.DIAGONAL_B, 6: Sh.HORIZONTAL_A}

    m = DStabilityModel()
    for k, (gu, gs, c, phi) in (soil_params or SOIL_PARAMS).items():
        s = Soil(name=NAMES[k - 1], code=soil_code(k))
        s.soil_weight_parameters.unsaturated_weight.mean = gu
        s.soil_weight_parameters.saturated_weight.mean = gs
        s.mohr_coulomb_parameters.cohesion.mean = c
        s.mohr_coulomb_parameters.friction_angle.mean = phi
        sid = m.add_soil(s)
        # GEOLib leaves soilvisualizations empty; the Console then paints every soil the same yellow
        m.datastructure.soilvisualizations.SoilVisualizations.append(PersistableSoilVisualization(
            SoilId=sid, Color="#FF" + COLORS[k - 1].lstrip("#").upper(), PersistableShadingType=shading[k]))
    for f, r in zip(faces, rings):
        layer = PersistableLayer(Id=str(m._get_next_id()), Label=f"L{f['label']}_{NAMES[f['cls'] - 1].split()[0]}",
                                 Points=[PersistablePoint(X=x, Z=z) for x, z in r])
        m._get_geometry(0, 0).Layers.append(layer)
        m._get_soil_layers(0, 0).add_soillayer(layer_id=layer.Id, soil_id=m.soils.get_soil(soil_code(f["cls"])).Id)

    grid, tang, crest_toe = search_settings(surface, z_bottom)
    m.set_model(DStabilityBishopBruteForceAnalysisMethod(
        search_grid=DStabilitySearchGrid(bottom_left=Point(x=grid["x0"], z=grid["z0"]),
                                         number_of_points_in_x=grid["nx"], number_of_points_in_z=grid["nz"],
                                         space=grid["space"]),
        slip_plane_constraints=DStabilitySlipPlaneConstraints(
            is_size_constraints_enabled=True, minimum_slip_plane_depth=MIN_SLIP_DEPTH,
            minimum_slip_plane_length=MIN_SLIP_LENGTH),
        bottom_tangent_line_z=tang["bottom"], number_of_tangent_lines=tang["n"], space_tangent_lines=tang["space"]))
    return m, grid, tang, crest_toe


def calculate(model, path_out, console=None, timeout=600):
    """Run the D-Stability Console on the model, keep the calculated file at path_out and return the result."""
    model.serialize(Path(path_out))
    model.set_meta_property("dstability_console_path", Path(console or DEFAULT_CONSOLE))
    model.execute(timeout_in_seconds=timeout)
    return model.get_result(0, 0)