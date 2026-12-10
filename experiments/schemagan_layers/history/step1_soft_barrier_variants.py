"""Soft class barrier variants: between plain region merging (coarse) and the hard barrier (keeps lenses, over-splits).

STATUS: HISTORY (development only, not the current method), step 1 (segmentation). Variants between region merging without barrier (was 'E') and with a
hard barrier (was 'E2'): smoothing + soft barrier with min layer 60 px ('B-medium') or 120 px
('B-coarse'), and same-class sub-units ('B-coarse+sub'). B-coarse was chosen; it IS the method's
segmentation (segmentation.segment with its default settings).
segment_variant() below is the general version used by the history scripts (old defaults: 40 px, no
smoothing, no barrier = region merging without smoothing/barrier).
Output: local_data/history/step1_segmentation_alternatives/soft_barrier_variants/
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # method modules + config
import glob
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from config import HISTORY, SCHEMAGAN
from segmentation import (class_barrier, classify, dissolve, layer_classes, layer_stats, load, merge_small,
                          pixel_merge, smooth_ic, split_components)
from step1_options_with_classes import CLASSES, classify_first, draw

DATA = str(SCHEMAGAN / "*.csv")
OUT = HISTORY / "step1_segmentation_alternatives" / "soft_barrier_variants"

SMOOTH = dict(sigma_x=3, sigma_z=0.5)
VARIANTS = {
    "E (reference, coarse)": dict(),
    "E2 (reference, hard class barrier)": dict(barrier=class_barrier(40)),
    "B-medium: smooth + soft barrier>=150 px, min 60 px": dict(min_px=60, barrier=class_barrier(150), **SMOOTH),
    "B-coarse: smooth + soft barrier>=150 px, min 120 px": dict(min_px=120, barrier=class_barrier(150), **SMOOTH),
    "B-coarse+sub: as B-coarse + same-class sub-units dIC>=0.3": dict(
        min_px=120, barrier=class_barrier(150), keep_distinct=dict(delta_min=0.3, d_min=1.0, min_sub_px=150),
        **SMOOTH),
}
SHORT = ["E", "E2", "B-medium", "B-coarse", "B-coarse+sub"]


def distinct(a, b, delta_min, d_min, min_sub_px):
    """Are two same-class regions different enough to stay separate layers ('B-coarse+sub')?"""
    if min(a["n"], b["n"]) < min_sub_px:
        return False
    dm = abs(a["mean"] - b["mean"])
    sd = np.sqrt((a["var"] * a["n"] + b["var"] * b["n"]) / (a["n"] + b["n"]))
    return dm >= delta_min and dm / max(sd, 1e-9) >= d_min


def segment_variant(ic, mask, dic=0.3, min_px=40, sigma_x=0.0, sigma_z=0.0, barrier=None, keep_distinct=None):
    """General segmentation; with the defaults = region merging without smoothing or barrier (was 'E')."""
    keep = (lambda a, b: distinct(a, b, **keep_distinct)) if keep_distinct else None
    seg = pixel_merge(smooth_ic(ic, mask, sigma_x, sigma_z), mask, dic, barrier)
    lab = merge_small(split_components(seg, mask), ic, min_px)
    lab = dissolve(lab, ic, keep)
    lab = merge_small(lab, ic, min_px)
    lab = dissolve(lab, ic, keep)
    return lab, layer_classes(lab, ic)


def metrics(lab, ic, mask):
    """Simplicity vs fidelity numbers used to compare variants."""
    n = len(np.unique(lab[mask]))
    edges = sum(((a != b) & (a > 0) & (b > 0)).sum() for a, b in ((lab[:, :-1], lab[:, 1:]), (lab[:-1], lab[1:])))
    slivers = 0
    for i in np.unique(lab[mask]):
        rr, cc = np.nonzero(lab == i)
        if rr.size / len(np.unique(cc)) < 1.5 or rr.size / len(np.unique(rr)) < 3:
            slivers += 1
    mat = layer_classes(lab, ic)
    agree = float(np.mean(classify(ic[mask]) == mat[mask]))
    sd = float(np.sqrt(sum(ic[lab == i].var() * (lab == i).sum() for i in np.unique(lab[mask])) / mask.sum()))
    return dict(layers=n, boundary_px=int(edges), slivers=slivers, class_agreement=round(agree, 3),
                within_sd=round(sd, 3))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    files = sorted(glob.glob(DATA))
    ic0, m0 = load(files[0])
    _, matc = classify_first(ic0, m0)
    lens_ref = np.zeros(m0.shape, bool)
    lens_ref[2:14, 40:105] = matc[2:14, 40:105] == 4

    rows = []
    for f in files:
        sec = Path(f).stem
        ic, mask = load(f)
        fig, axs = plt.subplots(len(VARIANTS), 1, figsize=(15, 2.3 * len(VARIANTS)))
        for ax, (name, kw), short in zip(axs, VARIANTS.items(), SHORT):
            lab, mat = segment_variant(ic, mask, **kw)
            m = metrics(lab, ic, mask)
            lens = f"; lens {((mat == 4) & lens_ref).sum()}/{lens_ref.sum()} px" if f == files[0] else ""
            draw(ax, lab, mat, mask, f"{name}  ->  {m['layers']} layers, class agreement {m['class_agreement']}, "
                                     f"within-layer sd {m['within_sd']}{lens}")
            rows.append(f"{sec},{short},{m['layers']},{m['slivers']},{m['boundary_px']},{m['class_agreement']},"
                        f"{m['within_sd']}")
            d = OUT / sec
            d.mkdir(exist_ok=True)
            np.savetxt(d / f"{short}_labels.csv", lab, fmt="%d", delimiter=",")
            pd.DataFrame(layer_stats(lab, ic)).to_csv(d / f"{short}_layer_stats.csv", index=False)
        axs[0].legend(handles=[Patch(color=c[2], label=c[0]) for c in CLASSES], ncol=6, fontsize=8,
                      loc="lower right", bbox_to_anchor=(1, 1.15))
        fig.suptitle(sec, x=0.01, ha="left")
        fig.tight_layout()
        fig.savefig(OUT / f"{sec}_B_variants.png", dpi=110)
        plt.close(fig)
    (OUT / "metrics.csv").write_text("section,variant,layers,slivers,boundary_px,class_agreement,within_sd\n"
                                     + "\n".join(rows) + "\n")
    print("\n".join(rows))


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    main()
