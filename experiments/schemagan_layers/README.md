# SchemaGAN IC matrix → soil layers → D-Stability (experiments)

This folder turns SchemaGAN output (an `x, z, IC` matrix per cross-section) into soil-layer polygons and D-Stability
models (`.stix`). The number of layers is never fixed: it follows from the data.

It is a **work in progress** on branch `feature/schemagan-clustering`. The plan is to move the method into a tested
`d_series_parser` module later.

## The method (v3, current)

| Step | Module | What it does |
|---|---|---|
| 1. Segmentation | [segmentation.py](segmentation.py) | IC → layers. Each pixel gets a Robertson / Lengkeek class (6, 5, 4, 3a, 3b, 2). The IC is smoothed anisotropically (σx = 3 px, σz = 0.5 px). Region merging stops at an IC contrast of 0.3, with a *soft* class barrier: two regions of different classes stop merging once both are ≥ 150 px. Regions under 120 px are merged into a neighbour, and neighbours of the same class are dissolved. Writes per-layer IC statistics. |
| 2. Polygons + ground surface | [ground_surface.py](ground_surface.py) | Converts pixels to real coordinates (m along the section, m NAP) using the vow_schGAN frame JSON. Pixels are about 0.22–0.30 m wide and 0.38 m high. The top is cut to the AHN ground line, thinned with Douglas–Peucker at 0.05 m. |
| 3. Simplification | [run_method.py](run_method.py) (`simplify`) | `shapely.coverage_simplify` at 0.6 m on the boundaries *between* layers only. The surface, sides and bottom stay exact. |
| 4. D-Stability export | [dstability_export.py](dstability_export.py) | Builds hole-free, noded layers (shared vertices on both sides) and picks start points that avoid the closing-edge bug. Runs a Bishop brute-force search through the D-Stability Console. |

[run_method.py](run_method.py) runs all four steps for every section. Each step is saved (figures, csv, GeoJSON,
`.stix`, `report.txt`) to `local_data/method/<section>/`, and `local_data/method/README.txt` explains every file.

Soil parameters are **provisional**: one set per class. The model is dry, with no water levels yet.

### Changelog

- **v1**: region merging at IC contrast 0.3 (old "option E"); pixel scale (1 px = 1 m); surface taken from the mask.
- **v2**: adds smoothing and the soft class barrier (old "B-coarse"), which keeps lenses without over-splitting. Still pixel scale.
- **v3**: real scale from the vow_schGAN frame; AHN ground surface; 0.6 m simplification of internal boundaries only.

When the method changes, its old output moves to `local_data/history/earlier_versions/vN_<what changed>`.

## Running

```powershell
cd experiments\schemagan_layers
python run_method.py             # all sections
python run_method.py "O62,7"     # sections whose file name contains "O62,7"
```

Settings live as constants at the top of [segmentation.py](segmentation.py), [run_method.py](run_method.py) and
[dstability_export.py](dstability_export.py). To use a different D-Stability Console, set `DSTABILITY_CONSOLE` (default:
D-Stability 2025.01).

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

The method is only the five modules above. [history/](history) holds the development scripts for everything that
was tried before choosing it. They are kept so the experiments can be reproduced and reused to build other
methods, but they are not part of the method and are not maintained with it. They are grouped by the method step they belong to:
`step1_*` segmentation, `step2_*` ground surface, `step3_*` simplification, `step4_*` D-Stability. Each script's
docstring starts with a STATUS line (adopted / rejected / replaced by …). [history/README.md](history/README.md)
lists them all and maps the old names (options A–F, E2, B-coarse, Parts A–D, `pipeline_*`) to the new ones.

The history scripts import the method modules. Some of them still work in pixel units (1 px = 1 m) because they
were written before the real-scale step.

## Presentation

[docs/SchemaGAN_soil_layers_method.pptx](docs/SchemaGAN_soil_layers_method.pptx) explains the method (v3) step by
step. Its appendix covers everything that was tried before, with the reason each alternative was rejected or adopted.

### Dependencies beyond `requirements.txt`

- `shapely >= 2.1`. `coverage_simplify` and `coverage_is_valid` are not available in the pinned 2.0.1.
- `numpy`, `pandas`, `scipy`, `scikit-image`, `scikit-learn`, `matplotlib`, `Pillow`.
- `d-geolib` and the D-Stability Console (Windows), for the export and the calculation.

## Next steps

- Soil parameters per layer from `layer_statistics.csv`.
- Water levels from existing D-Stability models.
- Segmentation thresholds in m² instead of pixels, so they do not depend on resolution.
- Extend `d_series_parser/d_stability_parser.py`, move into a tested module, and install it in vow_schGAN with
  `pip install -e`.
