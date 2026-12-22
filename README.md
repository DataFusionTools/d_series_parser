# d_series_parser
Functionality regarding the d-series parser part of the datafusiontools.

## Branch `feature/schemagan-clustering`: SchemaGAN soil layers

This branch adds the module `d_series_parser.schemagan_layers`. It turns the output of one SchemaGAN
cross-section (an Ic matrix from the [vow_schGAN](https://github.com/Deltares-research/vow_schGAN) project)
into soil-layer polygons and a D-Stability model (`.stix`). The number of layers follows from the data.

The method has four steps (see [experiments/schemagan_layers/README.md](experiments/schemagan_layers/README.md) for details):

1. Segmentation: Ic to layers (soil class per pixel, smoothing, region merging).
2. Polygons in metres (m along the section, m NAP), cut at the ground surface.
3. Simplification of the boundaries between layers.
4. D-Stability export, with an optional Bishop slip-circle search through the D-Stability Console.

### Input

One cross-section folder with:

- `<stem>_schemagan_output_masked.csv`: Ic matrix, empty above the ground surface.
- `<stem>_schemagan_frame.json`: frame (position, size and depth of the matrix).
- The ground profile csv named in `frame["profile_csv"]`.

These files are written by vow_schGAN. `ic_to_layers` raises a `ValueError` if the frame and the ground profile do not
reproduce the mask.

### Use

```python
from d_series_parser.schemagan_layers import read_section, ic_to_layers, write_dstability, process_folder

section = read_section(cs_folder)                    # or read_section(ic_csv=..., frame_json=..., profile_csv=...)
layers = ic_to_layers(section)                       # layers.polygons (shapely), layers.statistics_table()
out = write_dstability(layers, "model.stix", calculate=True)   # out.factor_of_safety

# or in one call: GeoJSON, statistics csv and .stix are written to <cs_folder>/layers
layers, out = process_folder(cs_folder, calculate=False)
```

Segmentation sizes are set with `Settings` (in pixels). `calculate=True` needs the D-Stability Console. It defaults to
D-Stability 2025.01. Set the environment variable `DSTABILITY_CONSOLE` to use another one.

### Installation

The package declares Python >= 3.12, but the layers module only needs `numpy`, `pandas`, `scipy`, `shapely >= 2.1` and
`d-geolib`, and works on Python 3.10. To install it into an existing environment without changing other packages:

```
pip install --no-deps --ignore-requires-python "git+https://github.com/DataFusionTools/d_series_parser@feature/schemagan-clustering"
```

For development, clone the repository and use `pip install -e <path> --no-deps --ignore-requires-python`.

### Limitations

- Soil parameters are provisional (one set per soil class).
- The model is dry (no water levels).
- The slip-circle search assumes the slope is to the right of the crest.
- Segmentation sizes are in pixels, so the layer size depends on the matrix resolution.
- Some sections fail with a "face still has a hole" error when the D-Stability layers are built.

The method is work in progress.
