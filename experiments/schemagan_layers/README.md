# SchemaGAN IC matrix → soil layers → D-Stability (experiments)

Experimental work on turning SchemaGAN output (an `x, z, IC` matrix per cross-section) into soil-layer polygons and
D-Stability models (`.stix`). The number of layers is never fixed: it follows from the data.

This folder is a **work in progress** on branch `feature/schemagan-clustering`. The plan is to move the adopted parts into a
tested `d_series_parser` module later.

## Adopted pipeline (`pipeline_e.py`, `METHOD=Bcoarse`)

1. **Segmentation** (`layers_lib.segment`): IC → Robertson soil-behaviour classes (6, 5, 4, 3a, 3b, 2).
   - Anisotropic smoothing: σx = 3 px, σz = 0.5 px.
   - Region merging with a *soft* class barrier: regions of different classes only merge if the smaller one is under 150 px.
   - Minimum region size: 120 px.
   - Writes `layer_statistics.csv` (IC statistics per layer, for later parameter assignment).
2. **Polygons at real scale** (`surface_ahn.py`). The pixel → metre / m NAP mapping is read from the vow_schGAN frame JSON.
   - Pixels are not 1 m × 1 m: about 0.22–0.30 m wide and 0.38 m high.
   - The top of the model is cut to the AHN ground line, thinned with Douglas–Peucker at 0.05 m. This replaces the pixel staircase.
3. **Simplification**: `shapely.coverage_simplify`, tolerance 0.6 m, internal boundaries only. The AHN surface and the frame stay exact.
4. **D-Stability export** (d-geolib).
   - Hole-free, noded layers: shared vertices on both sides of every boundary. This is needed or D-Stability ignores lenses.
   - Bishop analysis with a brute-force search grid, run through the D-Stability Console.
   - Soil parameters are **provisional** (one set per class). The model is dry: water levels are not included yet.

Every step is saved (figures, GeoJSON, `.stix`) to `local_data/pipeline_<METHOD>_AHN/<section>/`.

## Data (not committed)

The repository is public, so all data stays in the git-ignored `local_data/` folder. The location can be changed with the
`SCHEMAGAN_LOCAL_DATA` environment variable; see `config.py`.

```
local_data/
  schemagan/<section>_schemagan_output_masked.csv   SchemaGAN IC matrix (32 x 512, NaN above ground)
  AHN/<section>_schemagan_frame.json                 frame JSON written by vow_schGAN (pixel -> m / m NAP)
  AHN/<profile csv named in the frame JSON>          AHN ground profile
```

## Running

```powershell
cd experiments\schemagan_layers
$env:METHOD = "Bcoarse"          # default; E / E2 reproduce rejected options
python pipeline_e.py "O62,7"     # optional section filter; all sections when omitted
```

To use a different D-Stability Console, set `DSTABILITY_CONSOLE` (default: D-Stability 2025.01).

### Dependencies beyond `requirements.txt`

- `shapely >= 2.1`. `coverage_simplify` and `coverage_is_valid` are not available in the pinned 2.0.1.
- `numpy`, `pandas`, `scipy`, `scikit-image`, `scikit-learn`, `matplotlib`, `Pillow`.
- `d-geolib` and the D-Stability Console (Windows), for the export and the calculation.
- `python-pptx`, only for `make_ppt.py`.

## Script status

| Script | Status | Notes |
|---|---|---|
| `pipeline_e.py` | **adopted** | Main pipeline |
| `layers_lib.py` | **adopted** | Segmentation (B-coarse) and layer statistics |
| `surface_ahn.py` | **adopted** | Real coordinates and AHN ground surface |
| `config.py` | **adopted** | Paths |
| `compare_segmentation.py` | exploratory | Options A–F compared; only `load()` and `region_merge()` are reused |
| `vote.py` | exploratory | Vote figures; only `CLASSES` and `two_stage()` are reused |
| `two_stage.py` | exploratory | Superseded by `layers_lib.segment()` |
| `e2.py` | exploratory, rejected | Hard class barrier: over-splits |
| `a_stats.py`, `a_hidden.py` | exploratory, rejected | Statistical splitting of same-class layers: not adopted |
| `b_variants.py` | exploratory | Variants between E and E2; B-coarse was chosen |
| `c_smoothing.py` | exploratory, rejected | Chaikin boundary smoothing looked artificial |
| `dstab_trials.py` | exploratory | D-Stability geometry trials; lessons are in `pipeline_e.py` |
| `fos_investigation.py` | exploratory | Closing-edge bug; the fix is `dstab_rings()` |
| `surface_proposal.py` | exploratory, not adopted | Synthetic top surface (S1/S2); AHN is used instead |
| `surface_diag.py`, `ahn_compare.py`, `method_figs.py`, `make_ppt.py` | figures / diagnostics | Presentation material |

The exploratory scripts are kept so the decisions can be reproduced. They are not part of the pipeline. Some of them
still work in pixel units (1 px = 1 m) because they were written before the real-scale step.

## Next steps

- Soil parameters per layer from `layer_statistics.csv`.
- Water levels from existing D-Stability models.
- Segmentation thresholds in m² instead of pixels, so they do not depend on resolution.
- Move into a tested module and install it in vow_schGAN with `pip install -e`.
