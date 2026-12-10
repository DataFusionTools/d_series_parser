"""A (part 2): re-segment each E layer on its own with a finer contrast; are the sub-zones meaningful?

STATUS: HISTORY (development only, not the current method), step 1 (segmentation). Second part of the sub-unit check: re-segment every layer on its own
with a finer contrast (dIC 0.15). Conclusion: no statistical splitting.
Output: local_data/history/step1_segmentation_alternatives/sublayer_statistics/
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # method modules + config
import csv
import glob
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from skimage.segmentation import find_boundaries

from segmentation import CLASSES, adjacency, layer_classes, load, merge_small, pixel_merge, split_components
from step1_soft_barrier_variants import segment_variant as segment
from config import HISTORY, SCHEMAGAN

OUT = HISTORY / "step1_segmentation_alternatives" / "sublayer_statistics"
COLORS = [c[2] for c in CLASSES]
SUB_DIC, SUB_MIN = 0.15, 100

rows = []
files = sorted(glob.glob(str(SCHEMAGAN / "*.csv")))
fig, axs = plt.subplots(len(files), 1, figsize=(16, 3.0 * len(files)))
for ax, f in zip(axs, files):
    name = os.path.basename(f).split("_schemagan")[0]
    ic, mask = load(f)
    lab, mat = segment(ic, mask)
    sub = np.zeros_like(lab)
    for L in np.unique(lab[mask]):
        m = lab == L
        s = merge_small(split_components(pixel_merge(ic, m, SUB_DIC), m), ic, SUB_MIN)
        sub[m] = s[m] + sub.max()
    for i, j in sorted(adjacency(sub)):
        Li, Lj = np.bincount(lab[sub == i]).argmax(), np.bincount(lab[sub == j]).argmax()
        if Li != Lj:
            continue
        a, b = ic[sub == i], ic[sub == j]
        dm = abs(a.mean() - b.mean())
        sd = np.sqrt((a.var() * a.size + b.var() * b.size) / (a.size + b.size))
        rows.append(dict(section=name, E_layer=int(Li), n_a=a.size, n_b=b.size, mean_a=round(a.mean(), 3),
                         mean_b=round(b.mean(), 3), delta_mean=round(dm, 3), cohens_d=round(dm / sd, 2),
                         keep=bool(dm >= 0.25 and dm / sd >= 1.0)))
    ax.imshow(np.ma.masked_where(~mask, mat - 1), cmap=ListedColormap(COLORS), vmin=-0.5,
              vmax=len(COLORS) - 0.5, aspect="auto", interpolation="nearest")
    ax.imshow(np.ma.masked_where(~(find_boundaries(sub, mode="inner") & mask), np.ones(mask.shape)),
              cmap="Greys", vmin=0, vmax=1, alpha=0.35, aspect="auto", interpolation="nearest")
    ax.imshow(np.ma.masked_where(~(find_boundaries(lab, mode="inner") & mask), np.ones(mask.shape)),
              cmap="gray_r", vmin=0, vmax=1, aspect="auto", interpolation="nearest")
    for r in rows:
        if r["section"] == name and r["keep"]:
            pass
    nsub = len(np.unique(sub[mask]))
    nkeep = sum(r["keep"] for r in rows if r["section"] == name)
    ax.set_title(f"{name}: E layers (black lines) and sub-zones inside them at dIC={SUB_DIC}, >= {SUB_MIN} px "
                 f"(grey lines): {nsub} sub-zones; same-layer neighbour pairs with dIC >= 0.25 and d >= 1: {nkeep}",
                 fontsize=9, loc="left")
    ax.set_xticks([]); ax.set_yticks([])
fig.tight_layout()
fig.savefig(OUT / "hidden_subzones_inside_E_layers.png", dpi=90)
with open(OUT / "hidden_subzones_pairs.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
for r in rows:
    print(r)
