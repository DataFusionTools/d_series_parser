"""Reading the files that vow_schGAN writes, and writing GeoJSON.

A vow_schGAN cross-section folder contains (stem = e.g. "cs_O62,7"):
    <stem>_schemagan_output_masked.csv   n_rows x n_cols IC, empty fields above the ground surface
    <stem>_schemagan_frame.json          pixel -> metre / m NAP mapping, names the ground profile csv
    <profile_csv from the frame>         ground profile along the section (columns dist, elev_NAP)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import shapely

from .segmentation import NAMES

MASKED_SUFFIX = "_schemagan_output_masked.csv"
FRAME_SUFFIX = "_schemagan_frame.json"


def read_ic_csv(path):
    """SchemaGAN IC csv -> (ic, mask); mask is True for soil, False above the ground surface (NaN)."""
    a = np.genfromtxt(path, delimiter=",")
    return a, ~np.isnan(a)


def read_frame(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_ground_profile(path):
    """Ground profile csv -> (dist, elev) sorted by distance along the section."""
    p = pd.read_csv(path, sep=None, engine="python")
    p.columns = [c.strip().lower() for c in p.columns]
    p = p.dropna(subset=["dist", "elev_nap"]).sort_values("dist")
    return p["dist"].to_numpy(float), p["elev_nap"].to_numpy(float)


def section_files(folder, stem=None):
    """(masked IC csv, frame json) in a vow_schGAN cross-section folder. stem is needed only if there are several."""
    folder = Path(folder)
    masked = sorted(folder.glob(f"{stem or '*'}{MASKED_SUFFIX}"))
    if len(masked) != 1:
        raise FileNotFoundError(f"expected one *{MASKED_SUFFIX} in {folder} (stem={stem}), found {len(masked)}")
    stem = masked[0].name[: -len(MASKED_SUFFIX)]
    frame = folder / f"{stem}{FRAME_SUFFIX}"
    if not frame.exists():
        raise FileNotFoundError(frame)
    return masked[0], frame


def write_geojson(items, path, extra=None):
    """[dict(label, cls, poly)] -> GeoJSON FeatureCollection (coordinates: m along the section, m NAP)."""
    feats = []
    for k, p in enumerate(items):
        props = dict(id=k, label=p["label"], soil_class=NAMES[p["cls"] - 1], area_m2=round(p["poly"].area, 2),
                     n_vertices=len(p["poly"].exterior.coords) - 1, n_holes=len(p["poly"].interiors))
        if extra:
            props.update(extra(p))
        feats.append(dict(type="Feature", properties=props, geometry=json.loads(shapely.to_geojson(p["poly"]))))
    Path(path).write_text(json.dumps(dict(type="FeatureCollection", features=feats), indent=1))