"""Two-stage pipeline: segment -> assign material -> dissolve same-material neighbours -> merge small.

STATUS: HISTORY (development only, not the current method), step 1 (segmentation). First try of 'segment, then assign a class, then clean up' on
several segmentations. Replaced by the two_stage() clean-up in step1_options_with_classes.py and later
by the clean-up inside segmentation.segment().
Output: local_data/history/step1_segmentation_alternatives/segmentation_options/two_stage.png
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # method modules + config
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from skimage.segmentation import find_boundaries

from step1_segmentation_options import (DATA, OUT, ROBERTSON, load, merge_small, mean_image,
                                  region_merge, split_components, ward_threshold)


def materialise(lab, ic, mask):
    """Replace each region by the Robertson class of its mean IC, then split into connected parts."""
    mat = np.zeros(ic.shape, int)
    for i in np.unique(lab[mask]):
        mat[lab == i] = np.digitize(ic[lab == i].mean(), ROBERTSON) + 1
    return split_components(mat, mask), mat


def pipeline(ic, mask, seg, min_px):
    lab = merge_small(split_components(seg, mask), ic, min_px)
    lab, _ = materialise(lab, ic, mask)
    lab = merge_small(lab, ic, min_px)
    lab, mat = materialise(lab, ic, mask)
    return lab, mat


files = sorted(glob.glob(os.path.join(DATA, "*.csv")))
print("#polygons after material dissolve (min 40 px):")
for f in files:
    ic, mask = load(f)
    rm = [len(np.unique(pipeline(ic, mask, region_merge(ic, mask, d), 40)[0][mask])) for d in (0.2, 0.25, 0.3, 0.35, 0.4)]
    wd = [len(np.unique(pipeline(ic, mask, ward_threshold(ic, mask, t), 40)[0][mask])) for t in (5, 7.5, 10, 15, 20)]
    print(f"  {os.path.basename(f)[:9]} region-merge dIC=.2,.25,.3,.35,.4 -> {rm} | ward T=5,7.5,10,15,20 -> {wd}")

print("\nmin-size sensitivity (region merge dIC=0.3), min_px=20,40,80,160:")
for f in files:
    ic, mask = load(f)
    print(f"  {os.path.basename(f)[:9]} ->",
          [len(np.unique(pipeline(ic, mask, region_merge(ic, mask, 0.3), m)[0][mask])) for m in (20, 40, 80, 160)])

fig, axs = plt.subplots(len(files) * 3, 1, figsize=(13, 2.0 * 3 * len(files)))
for k, f in enumerate(files):
    ic, mask = load(f)
    name = os.path.basename(f)[:9]
    panels = [("input", None),
              ("region merge dIC=0.3 -> material dissolve", pipeline(ic, mask, region_merge(ic, mask, 0.3), 40)),
              ("ward T=10 -> material dissolve", pipeline(ic, mask, ward_threshold(ic, mask, 10), 40))]
    for j, (title, res) in enumerate(panels):
        ax = axs[3 * k + j]
        if res is None:
            ax.imshow(ic, cmap="viridis_r", vmin=1, vmax=4.2, aspect="auto")
            ax.set_title(f"{name}: input", fontsize=9)
        else:
            lab, mat = res
            ax.imshow(mean_image(lab, ic, mask), cmap="viridis_r", vmin=1, vmax=4.2, aspect="auto")
            b = np.ma.masked_where(~find_boundaries(lab, mode="inner") | ~mask, np.ones(ic.shape))
            ax.imshow(b, cmap="gray_r", vmin=0, vmax=1, aspect="auto", interpolation="nearest")
            mats = sorted(set(mat[mask]))
            ax.set_title(f"{name}: {title}: {len(np.unique(lab[mask]))} polygons, Robertson zones {mats}",
                         fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
fig.tight_layout()
fig.savefig(os.path.join(OUT, "two_stage.png"), dpi=75)
