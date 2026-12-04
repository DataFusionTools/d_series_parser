"""Paths shared by all scripts in this folder. Override with environment variables if your data lives elsewhere.

Expected layout of LOCAL_DATA (git-ignored, never committed):
    schemagan/<section>_schemagan_output_masked.csv   SchemaGAN IC matrix (32 x 512, NaN above ground)
    AHN/<section>_schemagan_frame.json                 pixel -> metre / m NAP mapping (from vow_schGAN)
    AHN/<profile_csv named in the frame JSON>          AHN ground profile (dist, x, y, elev_NAP)
All outputs (figures, GeoJSON, .stix, reports) are written below LOCAL_DATA as well.
"""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
LOCAL_DATA = Path(os.environ.get("SCHEMAGAN_LOCAL_DATA", REPO / "local_data"))
SCHEMAGAN = LOCAL_DATA / "schemagan"
AHN = LOCAL_DATA / "AHN"
SCRATCH = LOCAL_DATA / "experiments_scratch"
DSTAB_CONSOLE = Path(os.environ.get(
    "DSTABILITY_CONSOLE", r"C:\Program Files\Deltares\D-GEO Suite\D-Stability 2025.01\bin\D-Stability Console.exe"))
