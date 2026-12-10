"""Compatibility wrapper for the history scripts: the segmentation lives in d_series_parser.schemagan_layers."""
from d_series_parser.schemagan_layers.files import read_ic_csv as load  # noqa: F401
from d_series_parser.schemagan_layers.segmentation import *  # noqa: F401,F403
