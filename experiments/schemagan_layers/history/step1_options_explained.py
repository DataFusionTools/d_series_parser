"""Step-by-step figures explaining segmentation options C, D/E and F (for the decisions presentation).

STATUS: HISTORY (development only, not the current method), step 1 (segmentation). Step-by-step figures that explain the rejected options classify-first,
region merging without smoothing/barrier, and Ward (presentation appendix).
Output: local_data/history/step1_segmentation_alternatives/options_explained/
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # method modules + config
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from scipy import ndimage as ndi
from skimage.segmentation import find_boundaries

from step1_segmentation_options import load, merge_small, region_merge, split_components, ward_threshold
from step1_options_with_classes import CLASSES, MIN_PX, classify, two_stage
from config import HISTORY, SCHEMAGAN

SRC = str(SCHEMAGAN / "cs_O62,7_schemagan_output_masked.csv")
OUT = HISTORY / "step1_segmentation_alternatives" / "options_explained"
X1 = 260                                   # zoom: dike part of O62,7 (contains the 3a lens)
CMAP = ListedColormap([c[2] for c in CLASSES])


def show_ic(ax, img, mask, lab=None):
    ax.imshow(np.ma.masked_where(~mask, img)[:, :X1], cmap="viridis_r", vmin=1.5, vmax=4.0, aspect="auto",
              interpolation="nearest")
    edges(ax, lab, mask)


def show_cls(ax, cls, mask, lab=None):
    ax.imshow(np.ma.masked_where(~mask | (cls == 0), cls - 1)[:, :X1], cmap=CMAP, vmin=-0.5,
              vmax=len(CLASSES) - 0.5, aspect="auto", interpolation="nearest")
    edges(ax, lab, mask)


def edges(ax, lab, mask):
    if lab is not None:
        b = find_boundaries(lab, mode="inner") & mask
        ax.imshow(np.ma.masked_where(~b, np.ones(b.shape))[:, :X1], cmap="gray_r", vmin=0, vmax=1,
                  aspect="auto", interpolation="nearest")


def mean_img(lab, ic, mask):
    out = np.full(ic.shape, np.nan)
    for i in np.unique(lab[mask]):
        out[lab == i] = ic[lab == i].mean()
    return out


def n(lab, mask):
    return len(np.unique(lab[mask]))


def panels(rows, name):
    fig, axs = plt.subplots(len(rows), 1, figsize=(10, 1.55 * len(rows)))
    for ax, (title, fn) in zip(axs, rows):
        fn(ax)
        ax.set_title(title, fontsize=10, loc="left")
        ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout(h_pad=0.6)
    fig.savefig(OUT / name, dpi=130)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ic, mask = load(SRC)
    m = mask[:, :X1]

    # ---- C: classify first
    cls = np.where(mask, classify(ic), 0)

    def mode(v):
        v = v[v > 0].astype(int)
        return np.bincount(v).argmax() if len(v) else 0

    maj = np.where(mask, ndi.generic_filter(cls, mode, size=3, mode="constant", cval=0), 0)
    comp = split_components(maj, mask)
    clean = merge_small(comp, ic, MIN_PX)
    _, mat_c = two_stage(clean, ic, mask)
    lab_c, _ = two_stage(clean, ic, mask)
    panels([
        ("1  SchemaGAN IC input (dike part of O62,7; counts are for the full section)", lambda ax: show_ic(ax, ic, mask)),
        ("2  every pixel gets the class of its own IC value (noisy near class limits)", lambda ax: show_cls(ax, cls, mask)),
        ("3  3x3 majority filter: each pixel takes the most common class in its 3x3 window",
         lambda ax: show_cls(ax, maj, mask)),
        (f"4  connected areas of one class = regions ({n(comp, mask)} on full section); regions < {MIN_PX} px join the "
         f"neighbour with closest mean IC -> {n(lab_c, mask)} polygons", lambda ax: show_cls(ax, mat_c, mask, lab_c)),
    ], "C_classify_first.png")

    # ---- D / E: region merging
    rows = [("1  SchemaGAN IC input (dike part of O62,7; counts are for the full section)",
             lambda ax: show_ic(ax, ic, mask))]
    res = {}
    for tag, dic in (("D", 0.2), ("E", 0.3)):
        raw = split_components(region_merge(ic, mask, dic), mask)
        res[tag] = (raw, merge_small(raw, ic, MIN_PX), *two_stage(raw, ic, mask))
    raw, reg, lab, mat = res["E"]
    rows += [
        (f"2  E: merging stops at contrast 0.3 -> {n(raw, mask)} regions, {n(reg, mask)} after regions < {MIN_PX} px "
         f"join their most similar neighbour (colour = region MEAN IC)", lambda ax: show_ic(ax, mean_img(reg, ic, mask), mask, reg)),
        (f"3  E: class of each region's mean IC; touching regions of the same class joined -> {n(lab, mask)} polygons",
         lambda ax: show_cls(ax, mat, mask, lab)),
        (f"D: identical procedure with contrast 0.2 -> {n(res['D'][0], mask)} regions -> {n(res['D'][2], mask)} polygons",
         lambda ax: show_cls(ax, res["D"][3], mask, res["D"][2])),
    ]
    panels(rows, "DE_region_merging.png")

    # ---- F: Ward
    ward = split_components(ward_threshold(ic, mask, 10), mask)
    reg = merge_small(ward, ic, MIN_PX)
    lab, mat = two_stage(ward, ic, mask)
    panels([
        ("1  SchemaGAN IC input (dike part of O62,7; counts are for the full section)", lambda ax: show_ic(ax, ic, mask)),
        (f"2  Ward clustering stopped at threshold T = 10: clusters coloured by mean IC ({n(reg, mask)} regions)",
         lambda ax: show_ic(ax, mean_img(reg, ic, mask), mask, reg)),
        (f"3  class of mean IC; same-class neighbours joined -> {n(lab, mask)} polygons",
         lambda ax: show_cls(ax, mat, mask, lab)),
    ], "F_ward.png")


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    main()
