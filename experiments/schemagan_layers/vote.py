"""Vote figures: candidate layer models using the SchemaGAN (Lengkeek/Robertson) class table.

STATUS: EXPLORATORY - not part of the adopted pipeline.
Vote figures for the segmentation options. The pipeline only reuses CLASSES (class table and colours) and two_stage() (for METHOD=E / E2).
"""
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from scipy import ndimage as ndi
from skimage.segmentation import find_boundaries

from compare_segmentation import (DATA, OUT, load, merge_small, region_merge, split_components,
                                  ward_threshold)

# (label, upper IC bound, colour); last class is open-ended
CLASSES = [("6 sand", 2.05, "#f2d16b"), ("5 sand mix", 2.60, "#e8a65d"),
           ("4 silt mix", 2.95, "#9cc97a"), ("3a silty clay-clay", 3.30, "#5fa8d3"),
           ("3b organic clay", 3.60, "#3d5a99"), ("2 organic/peat", np.inf, "#5b3a29")]
BOUNDS = [c[1] for c in CLASSES[:-1]]
CMAP = ListedColormap([c[2] for c in CLASSES])
MIN_PX = 40


def classify(v):
    return np.digitize(v, BOUNDS) + 1


def materialise(lab, ic, mask):
    mat = np.zeros(ic.shape, int)
    for i in np.unique(lab[mask]):
        mat[lab == i] = classify(ic[lab == i].mean())
    return split_components(mat, mask), mat


def two_stage(seg, ic, mask):
    lab = merge_small(split_components(seg, mask), ic, MIN_PX)
    lab, _ = materialise(lab, ic, mask)
    lab = merge_small(lab, ic, MIN_PX)
    return materialise(lab, ic, mask)


def classify_first(ic, mask):
    cls = np.where(mask, classify(ic), 0)

    def mode(v):
        v = v[v > 0].astype(int)
        return np.bincount(v).argmax() if len(v) else 0

    cls = np.where(mask, ndi.generic_filter(cls, mode, size=3, mode="constant", cval=0), 0)
    lab = merge_small(split_components(cls, mask), ic, MIN_PX)
    return materialise(lab, ic, mask)


def draw(ax, lab, mat, mask, title):
    ax.imshow(np.ma.masked_where(~mask, mat - 1), cmap=CMAP, vmin=-0.5, vmax=len(CLASSES) - 0.5,
              aspect="auto", interpolation="nearest")
    if lab is not None:
        b = np.ma.masked_where(~find_boundaries(lab, mode="inner") | ~mask, np.ones(mask.shape))
        ax.imshow(b, cmap="gray_r", vmin=0, vmax=1, aspect="auto", interpolation="nearest")
    ax.set_title(title, fontsize=9, loc="left")
    ax.set_xticks([]); ax.set_yticks([])


def main():
    for f in sorted(glob.glob(os.path.join(DATA, "*.csv"))):
        ic, mask = load(f)
        name = os.path.basename(f).split("_schemagan")[0]
        raw = np.where(mask, classify(ic), 0)
        options = {
            "B  pixel classes (no clustering)": (None, raw),
            "C  classify-first + 3x3 majority + merge small": classify_first(ic, mask),
            "D  region merge dIC=0.2 -> classes": two_stage(region_merge(ic, mask, 0.2), ic, mask),
            "E  region merge dIC=0.3 -> classes": two_stage(region_merge(ic, mask, 0.3), ic, mask),
            "F  Ward T=10 -> classes": two_stage(ward_threshold(ic, mask, 10), ic, mask),
        }
        fig, axs = plt.subplots(len(options) + 1, 1, figsize=(13, 1.9 * (len(options) + 1)))
        axs[0].imshow(ic, cmap="viridis_r", vmin=1, vmax=4.2, aspect="auto")
        axs[0].set_title(f"A  {name}: SchemaGAN IC input", fontsize=9, loc="left")
        axs[0].set_xticks([]); axs[0].set_yticks([])
        for ax, (title, (lab, mat)) in zip(axs[1:], options.items()):
            n = "" if lab is None else f": {len(np.unique(lab[mask]))} polygons"
            draw(ax, lab, mat, mask, title + n)
        fig.legend(handles=[Patch(color=c[2], label=c[0]) for c in CLASSES], loc="lower center",
                   ncol=len(CLASSES), fontsize=8, frameon=False)
        fig.tight_layout(rect=(0, 0.03, 1, 1))
        fig.savefig(os.path.join(OUT, f"vote_{name}.png"), dpi=80)
        plt.close(fig)
        print(name, {k[:1]: (None if v[0] is None else len(np.unique(v[0][mask]))) for k, v in options.items()})


if __name__ == "__main__":
    main()
