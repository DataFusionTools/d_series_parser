"""SchemaGAN IC sections -> soil layers -> D-Stability models (method v3).

    from d_series_parser.schemagan_layers import read_section, ic_to_layers, write_dstability

    section = read_section(r"data\\cs\\cs_O62,7")        # vow_schGAN cross-section folder
    layers = ic_to_layers(section)
    write_dstability(layers, "cs_O62,7.stix")               # calculate=True runs the D-Stability Console

Or in one call: process_folder(cs_folder) -> GeoJSON per step, layer statistics csv and .stix in <folder>/layers.
The number of layers follows from the data. Soil parameters are provisional (one set per class) and the model
is dry. See experiments/schemagan_layers/README.md for the method and
experiments/schemagan_layers/docs/ for the presentation.
"""
from .dstability import SOIL_PARAMS
from .files import read_frame, read_ground_profile, read_ic_csv, write_geojson
from .pipeline import (DStabilityOutput, Section, SectionLayers, Settings, ic_to_layers, process_folder,
                       read_section, write_dstability)
from .segmentation import CLASSES, NAMES, classify

__all__ = ["CLASSES", "NAMES", "SOIL_PARAMS", "DStabilityOutput", "Section", "SectionLayers", "Settings",
           "classify", "ic_to_layers", "process_folder", "read_frame", "read_ground_profile", "read_ic_csv",
           "read_section", "write_dstability", "write_geojson"]
