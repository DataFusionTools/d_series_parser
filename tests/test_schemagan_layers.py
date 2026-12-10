import json

import numpy as np
import pandas as pd
import pytest
import shapely

from d_series_parser.schemagan_layers import Section, classify, ic_to_layers, process_folder

N_ROWS, N_COLS, CW, RH, TOP = 32, 128, 0.5, 0.375, 6.0


def synthetic_section(band_ics, left_m=0.0):
    """Dike-like ground (crest left, slope right) over horizontal IC bands of equal thickness."""
    frame = dict(left_m=left_m, right_m=left_m + N_COLS * CW, n_rows=N_ROWS, n_cols=N_COLS, col_width_m=CW,
                 row_height_m=RH, top_m_nap=TOP, bottom_m_nap=TOP - N_ROWS * RH)
    dist = left_m + np.array([0.0, 20.0, 40.0, 64.0])
    elev = np.array([5.0, 5.0, 1.0, 1.0])
    ground = np.interp(left_m + (np.arange(N_COLS) + 0.5) * CW, dist, elev)
    zc = TOP - (np.arange(N_ROWS) + 0.5) * RH
    bands = np.array_split(np.arange(N_ROWS), len(band_ics))
    ic = np.empty((N_ROWS, N_COLS))
    for rows, v in zip(bands, band_ics):
        ic[rows] = v
    ic[zc[:, None] > ground[None, :]] = np.nan
    return Section("cs_test", ic, frame, dist, elev)


@pytest.mark.parametrize("band_ics", [[3.7, 1.8], [2.9, 3.7, 1.8], [1.8, 2.9, 2.2, 3.7]])
def test_layers_follow_the_data(band_ics):
    sec = synthetic_section(band_ics)
    lay = ic_to_layers(sec)
    polys = [p["poly"] for p in lay.polygons]
    assert len(lay.polygons) == len(band_ics)
    top_down = sorted(lay.polygons, key=lambda p: -p["poly"].centroid.y)
    assert [p["cls"] for p in top_down] == list(classify(np.array(band_ics)))
    assert shapely.coverage_is_valid(polys)
    assert all(len(f["poly"].interiors) == 0 for f in lay.faces)
    x0, x1, zb, _ = lay.extent
    soil = shapely.Polygon([(x0, zb), *lay.ground_line, (x1, zb)])
    assert shapely.union_all(polys).symmetric_difference(soil).area < 1e-6


def test_left_offset_translates_geometry():
    a = ic_to_layers(synthetic_section([2.9, 1.8]))
    b = ic_to_layers(synthetic_section([2.9, 1.8], left_m=100.0))
    for p, q in zip(a.polygons, b.polygons):
        assert shapely.affinity.translate(p["poly"], 100.0).equals_exact(q["poly"], 1e-9)


def test_wrong_mask_is_rejected():
    sec = synthetic_section([2.9, 1.8])
    sec.elev = sec.elev - 1.0
    with pytest.raises(ValueError, match="mask"):
        ic_to_layers(sec)


def test_process_vow_schgan_folder(tmp_path):
    sec = synthetic_section([2.9, 3.7, 1.8])
    pd.DataFrame(sec.ic).to_csv(tmp_path / "cs_test_schemagan_output_masked.csv", header=False, index=False,
                                na_rep="")
    pd.DataFrame(dict(dist=sec.dist, elev_NAP=sec.elev)).to_csv(tmp_path / "cs_test_profile.csv", index=False)
    frame = dict(sec.frame, profile_csv="cs_test_profile.csv")
    (tmp_path / "cs_test_schemagan_frame.json").write_text(json.dumps(frame))

    layers, out = process_folder(tmp_path, calculate=False)

    assert len(layers.polygons) == 3
    assert out.path.exists() and out.factor_of_safety is None
    written = {p.name for p in (tmp_path / "layers").iterdir()}
    assert {"cs_test.stix", "cs_test_layer_statistics.csv", "cs_test_layers_dstability.geojson"} <= written
    fc = json.loads((tmp_path / "layers" / "cs_test_layers_dstability.geojson").read_text())
    assert len(fc["features"]) == len(layers.faces)
