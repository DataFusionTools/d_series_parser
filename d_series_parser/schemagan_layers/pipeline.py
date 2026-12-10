"""The method as an API: SchemaGAN IC section -> soil layers -> D-Stability model.

    section = read_section(cs_folder)              # or Section(name, ic, frame, dist, elev)
    layers = ic_to_layers(section)                 # steps 1-3 (+ hole-free D-Stability layers)
    out = write_dstability(layers, "model.stix")   # step 4; calculate=True runs the D-Stability Console
"""
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import dstability as dst
from . import geometry as geo
from . import segmentation as seg
from .files import read_frame, read_ground_profile, read_ic_csv, section_files, write_geojson

SURFACE_STEP = 0.25       # m, resampling of the ground line for the D-Stability surface / search settings


@dataclass
class Section:
    """One SchemaGAN cross-section: IC matrix (NaN above the ground), frame dict and ground profile."""
    name: str
    ic: np.ndarray
    frame: dict
    dist: np.ndarray
    elev: np.ndarray

    @property
    def mask(self):
        return ~np.isnan(self.ic)


@dataclass
class Settings:
    """All settings of the method (v3). Segmentation sizes are in pixels."""
    dic: float = seg.DIC
    sigma_x: float = seg.SIGMA_X
    sigma_z: float = seg.SIGMA_Z
    barrier_px: int = seg.BARRIER_PX
    min_px: int = seg.MIN_PX
    surface_tol: float = geo.SURFACE_TOL
    simplify_tol: float = geo.SIMPLIFY_TOL


@dataclass
class SectionLayers:
    """Result of ic_to_layers. Polygons are lists of dict(label, cls, poly); cls 1..6 indexes seg.CLASSES."""
    section: Section
    settings: Settings
    labels: np.ndarray            # step 1: layer id per pixel (0 above the ground)
    classes: np.ndarray           # step 1: soil class 1..6 per pixel
    statistics: list              # step 1: IC statistics per layer (input for soil parameters)
    ground_line: np.ndarray       # step 2: (n, 2) thinned ground line, m along section / m NAP
    polygons_raw: list            # step 2: polygons with pixel staircase between layers
    polygons: list                # step 3: simplified polygons (may contain holes = lenses)
    faces: list                   # step 4 geometry: hole-free layers for D-Stability
    rings: list = field(repr=False, default=None)
    cuts: list = field(repr=False, default=None)
    n_stray: int = 0

    @property
    def extent(self):
        """(x_left, x_right, z_bottom, z_top) in m along the section / m NAP."""
        return geo.frame_extent(self.section.frame)

    def surface(self, step=SURFACE_STEP):
        """Ground line resampled every `step` m: (xs, zs)."""
        x0, x1, _, _ = self.extent
        xs = np.arange(x0, x1, step)
        return xs, np.interp(xs, *self.ground_line.T)

    def statistics_table(self):
        return pd.DataFrame(self.statistics)


@dataclass
class DStabilityOutput:
    path: Path
    model: object
    grid: dict
    tangent: dict
    crest_toe: tuple
    path_calculated: Path = None
    result: object = None

    @property
    def factor_of_safety(self):
        return None if self.result is None else self.result.FactorOfSafety


def read_section(folder=None, stem=None, ic_csv=None, frame_json=None, profile_csv=None):
    """Read a section written by vow_schGAN.

    Either a cross-section folder (finds <stem>_schemagan_output_masked.csv and <stem>_schemagan_frame.json), or
    explicit file paths. The ground profile defaults to the csv named in the frame, next to the frame json."""
    if folder is not None:
        ic_csv, frame_json = section_files(folder, stem)
    ic_csv, frame_json = Path(ic_csv), Path(frame_json)
    frame = read_frame(frame_json)
    dist, elev = read_ground_profile(profile_csv or frame_json.parent / frame["profile_csv"])
    ic, _ = read_ic_csv(ic_csv)
    name = ic_csv.name.split("_schemagan")[0]
    return Section(name, ic, frame, dist, elev)


def ic_to_layers(section, settings=None, check=True):
    """Steps 1-3 of the method, plus the hole-free layer geometry that D-Stability needs.

    check: verify that frame + ground profile reproduce the SchemaGAN mask (guards against a wrong mapping)."""
    s = settings or Settings()
    fr, ic, mask = section.frame, section.ic, section.mask
    if ic.shape != (fr["n_rows"], fr["n_cols"]):
        raise ValueError(f"IC matrix {ic.shape} does not match the frame {(fr['n_rows'], fr['n_cols'])}")
    if check:
        bad = geo.check_mask(fr, section.dist, section.elev, mask)
        if bad:
            raise ValueError(f"frame + ground profile do not reproduce the SchemaGAN mask ({bad} pixels differ)")
    x0, x1, z_bot, z_top = geo.frame_extent(fr)
    dx, dz = fr["col_width_m"], fr["row_height_m"]

    lab, mat = seg.segment(ic, mask, s.dic, s.sigma_x, s.sigma_z, s.barrier_px, s.min_px)
    stats = seg.layer_stats(lab, ic, dx, dz)
    line = geo.ground_line(fr, section.dist, section.elev, s.surface_tol)
    raw, _, n_stray = geo.clip_to_ground(lab, mat, fr, line)
    raw = geo.drop_frame_vertices(raw, x0, x1, z_bot)
    simp = geo.simplify_boundaries(raw, s.simplify_tol, x0, x1, z_bot)
    cuts = dst.cut_lines(simp, dx, z_top, x0)
    faces = dst.node_faces(simp, cuts)
    assert abs(sum(f["poly"].area for f in faces) - sum(p["poly"].area for p in simp)) < 1e-6
    return SectionLayers(section, s, lab, mat, stats, line, raw, simp, faces, dst.dstab_rings(faces), cuts, n_stray)


def write_dstability(layers, path, soil_params=None, calculate=False, path_calculated=None, console=None,
                     timeout=600):
    """Step 4: write the D-Stability model; with calculate=True also run the D-Stability Console.

    soil_params: {class 1..6: (gamma_unsat, gamma_sat, cohesion, phi)}; default provisional dstability.SOIL_PARAMS.
    The calculated model goes to path_calculated (default <path>_calculated.stix); the input file stays clean."""
    path = Path(path)
    _, _, z_bot, _ = layers.extent
    model, grid, tang, crest_toe = dst.build_model(layers.faces, layers.rings, layers.surface(), z_bot, soil_params)
    model.serialize(path)
    out = DStabilityOutput(path, model, grid, tang, crest_toe)
    if calculate:
        out.path_calculated = Path(path_calculated or path.with_name(path.stem + "_calculated.stix"))
        out.result = dst.calculate(model, out.path_calculated, console, timeout)
    return out


def process_folder(folder, out_dir=None, stem=None, settings=None, soil_params=None, calculate=False,
                   console=None):
    """One vow_schGAN cross-section folder -> GeoJSON per step, layer statistics csv and a .stix model.

    Output goes to out_dir (default <folder>/layers). Returns (SectionLayers, DStabilityOutput)."""
    section = read_section(folder, stem)
    layers = ic_to_layers(section, settings)
    out = Path(out_dir or Path(folder) / "layers")
    out.mkdir(parents=True, exist_ok=True)
    n = section.name
    layers.statistics_table().to_csv(out / f"{n}_layer_statistics.csv", index=False)
    write_geojson(layers.polygons_raw, out / f"{n}_layers_step2_raw.geojson")
    write_geojson(layers.polygons, out / f"{n}_layers_step3_simplified.geojson")
    write_geojson(layers.faces, out / f"{n}_layers_dstability.geojson")
    res = write_dstability(layers, out / f"{n}.stix", soil_params, calculate, console=console)
    return layers, res