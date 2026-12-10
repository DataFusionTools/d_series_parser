# SchemaGAN IC matrix → soil layers → D-Stability (experiments)

This folder turns SchemaGAN output (an `x, z, IC` matrix per cross-section) into soil-layer polygons and D-Stability
models (`.stix`). The number of layers is never fixed: it follows from the data.

The method itself is the importable module
[`d_series_parser.schemagan_layers`](../../d_series_parser/schemagan_layers) (tests: `tests/test_schemagan_layers.py`).
This folder holds the evaluation runner, the development history and the presentation. It is a **work in progress**
on branch `feature/schemagan-clustering`.

## The method (v3, current)

| Step | Module | What it does |
|---|---|---|
| 1. Segmentation | [segmentation.py](../../d_series_parser/schemagan_layers/segmentation.py) | IC → layers. Each pixel gets a Robertson / Lengkeek class (6, 5, 4, 3a, 3b, 2). The IC is smoothed anisotropically (σx = 3 px, σz = 0.5 px). Region merging stops at an IC contrast of 0.3, with a *soft* class barrier: two regions of different classes stop merging once both are ≥ 150 px. Regions under 120 px are merged into a neighbour, and neighbours of the same class are dissolved. Writes per-layer IC statistics. |
| 2. Polygons + ground surface | [geometry.py](../../d_series_parser/schemagan_layers/geometry.py) | Converts pixels to real coordinates (m along the section, m NAP) using the vow_schGAN frame JSON. Pixels are about 0.22–0.30 m wide and 0.38 m high. The top is cut to the AHN ground line, thinned with Douglas–Peucker at 0.05 m. |
| 3. Simplification | [geometry.py](../../d_series_parser/schemagan_layers/geometry.py) (`simplify_boundaries`) | `shapely.coverage_simplify` at 0.6 m on the boundaries *between* layers only. The surface, sides and bottom stay exact. |
| 4. D-Stability export | [dstability.py](../../d_series_parser/schemagan_layers/dstability.py) | Builds hole-free, noded layers (shared vertices on both sides) and picks start points that avoid the closing-edge bug. Runs a Bishop brute-force search through the D-Stability Console. |

[pipeline.py](../../d_series_parser/schemagan_layers/pipeline.py) chains the steps (public API, see *Using it from another project*) and
[files.py](../../d_series_parser/schemagan_layers/files.py) reads the vow_schGAN files. [run_method.py](run_method.py) runs the method for every
test section and adds evaluation figures. Each step is saved (figures, csv, GeoJSON,
`.stix`, `report.txt`) to `local_data/method/<section>/`, and `local_data/method/README.txt` explains every file.

Soil parameters are **provisional**: one set per class. The model is dry, with no water levels yet.

### Changelog

- **v1**: region merging at IC contrast 0.3 (old "option E"); pixel scale (1 px = 1 m); surface taken from the mask.
- **v2**: adds smoothing and the soft class barrier (old "B-coarse"), which keeps lenses without over-splitting. Still pixel scale.
- **v3**: real scale from the vow_schGAN frame; AHN ground surface; 0.6 m simplification of internal boundaries only.

When the method changes, its old output moves to `local_data/history/earlier_versions/vN_<what changed>`.

## Using it from another project (e.g. vow_schGAN)

Install it editable in the other project's environment, so changes here are picked up directly. For the
vow_schGAN venv (Python 3.10, TensorFlow) use `--no-deps --ignore-requires-python`: the module works on Python 3.10
and only needs `numpy`, `pandas`, `scipy`, `shapely >= 2.1` and `d-geolib`, which that venv already has. This avoids
the Python >= 3.12 requirement and the heavy dependencies of the rest of `d_series_parser` (`core`, `pykrige`,
`topojson`). The module was checked there with d-geolib 2.8.0 and numpy 1.26 (same result as in this repo's venv).

```powershell
D:\codes\vow_schGAN\.venv\Scripts\python.exe -m pip install -e D:\codes\d_series_parser --no-deps --ignore-requires-python
```

```python
from d_series_parser.schemagan_layers import read_section, ic_to_layers, write_dstability, process_folder

# one vow_schGAN cross-section folder: <stem>_schemagan_output_masked.csv, <stem>_schemagan_frame.json and the
# ground profile csv named in the frame
section = read_section(cs_folder)                  # or read_section(ic_csv=..., frame_json=..., profile_csv=...)
layers = ic_to_layers(section)                     # steps 1-3; raises ValueError if frame + profile != mask
layers.polygons                                    # [dict(label, cls, poly)] shapely polygons, m / m NAP
layers.statistics_table()                          # IC statistics per layer (pandas DataFrame)
out = write_dstability(layers, "model.stix", calculate=True)   # step 4; out.factor_of_safety

# or everything at once -> <cs_folder>/layers/: GeoJSON per step, layer statistics csv and .stix
layers, out = process_folder(cs_folder, calculate=False)
```

Settings are passed with `Settings(...)` (`ic_to_layers(section, Settings(min_px=200))`), soil parameters per class
with `soil_params={class: (gamma_unsat, gamma_sat, cohesion, phi)}`. The input matrix can also be passed directly
with `Section(name, ic, frame, dist, elev)`. To use a different D-Stability Console, pass `console=` or set
`DSTABILITY_CONSOLE` (default: D-Stability 2025.01).

**Limitations (provisional):**

- Soil parameters are one provisional set per class (`dstability.SOIL_PARAMS`); the model is dry (no water levels).
- The slip-circle search grid assumes the slope is to the **right** of the crest (`dstability.search_settings`).
- Segmentation sizes (`barrier_px`, `min_px`) are in pixels, so they depend on the SchemaGAN resolution.
- Requires `shapely >= 2.1` (`coverage_simplify`), `d-geolib`, and the D-Stability Console (Windows) to calculate.

## Running the evaluation on the test sections

```powershell
cd experiments\schemagan_layers
python run_method.py             # all sections
python run_method.py "O62,7"     # sections whose file name contains "O62,7"
```

## Data (not committed)

The repository is public, so all data stays in the git-ignored `local_data/` folder. Only the presentation in `docs/`
shows figures of the three test sections. The location can be changed with
`SCHEMAGAN_LOCAL_DATA`; see [config.py](config.py).

```
local_data/
  README.txt          index + old -> new name mapping
  input/schemagan/    <section>_schemagan_output_masked.csv  (32 x 512 IC, NaN above ground)
  input/ahn/          <section>_schemagan_frame.json (pixel -> m / m NAP) + AHN ground profile csv
  method/             output of run_method.py (current method only)
  history/            output of the history scripts, same structure as history/ below
  scratch/            temporary
```

## History: development scripts only (NOT the method)

The method is only the package module above. [history/](history) holds the development scripts for everything that
was tried before choosing it. They are kept so the experiments can be reproduced and reused to build other
methods, but they are not part of the method and are not maintained with it. They are grouped by the method step they belong to:
`step1_*` segmentation, `step2_*` ground surface, `step3_*` simplification, `step4_*` D-Stability. Each script's
docstring starts with a STATUS line (adopted / rejected / replaced by …). [history/README.md](history/README.md)
lists them all and maps the old names (options A–F, E2, B-coarse, Parts A–D, `pipeline_*`) to the new ones.

The history scripts import the method (through `run_method.py` and the `segmentation.py` shim). Some of them still work in pixel units (1 px = 1 m) because they
were written before the real-scale step.

## Presentation

[docs/SchemaGAN_soil_layers_method.pptx](docs/SchemaGAN_soil_layers_method.pptx) explains the method (v3) step by
step. Its appendix covers everything that was tried before, with the reason each alternative was rejected or adopted.

### Dependencies

The package needs `numpy`, `pandas`, `scipy`, `shapely >= 2.1` and `d-geolib` (in `setup.cfg`). The evaluation and
history scripts also use `matplotlib`, `scikit-image`, `scikit-learn` and `Pillow`.

## Next steps

- Soil parameters per layer from `layer_statistics.csv`.
- Water levels from existing D-Stability models.
- Segmentation thresholds in m² instead of pixels, so they do not depend on resolution.
- Slip-search settings for slopes on either side.
- Call it from vow_schGAN.
