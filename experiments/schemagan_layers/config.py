"""Paths shared by all scripts. Override with environment variables if your data lives elsewhere.

Layout of LOCAL_DATA (git-ignored, never committed):
    input/schemagan/<section>_schemagan_output_masked.csv   SchemaGAN IC matrix (32 x 512, NaN above ground)
    input/ahn/<section>_schemagan_frame.json                 pixel -> metre / m NAP mapping (from vow_schGAN)
    input/ahn/<profile csv named in the frame JSON>          AHN ground profile (dist, x, y, elev_NAP)
    method/        output of the current method (run_method.py)
    history/       everything we tried before (scripts in history/), grouped per method step
    presentation/  the presentation and its figures
    scratch/       throw-away output
"""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
LOCAL_DATA = Path(os.environ.get("SCHEMAGAN_LOCAL_DATA", REPO / "local_data"))
INPUT = LOCAL_DATA / "input"
SCHEMAGAN = INPUT / "schemagan"
AHN = INPUT / "ahn"
METHOD_OUT = LOCAL_DATA / "method"
HISTORY = LOCAL_DATA / "history"
PRESENTATION = LOCAL_DATA / "presentation"
SCRATCH = LOCAL_DATA / "scratch"
DSTAB_CONSOLE = Path(os.environ.get(
    "DSTABILITY_CONSOLE", r"C:\Program Files\Deltares\D-GEO Suite\D-Stability 2025.01\bin\D-Stability Console.exe"))
