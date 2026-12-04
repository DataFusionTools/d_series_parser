"""Part B: segmentation variants between E (coarse) and E2 (lens-preserving but over-split).

STATUS: EXPLORATORY - not part of the adopted pipeline.
Part B: variants between E and E2. B-coarse was chosen and is built into pipeline_e.py (METHOD=Bcoarse).
"""
import glob
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from layers_lib import class_barrier, layer_stats, load, metrics, segment
from vote import CLASSES, classify_first, draw
from config import LOCAL_DATA

DATA = str(LOCAL_DATA / "schemagan/*.csv")
OUT = (LOCAL_DATA / "B_segmentation_variants")

SMOOTH = dict(sigma_x=3, sigma_z=0.5)
VARIANTS = {
    "E (reference, coarse)": dict(),
    "E2 (reference, hard class barrier)": dict(barrier=class_barrier(40, 0.0)),
    "B-medium: smooth + soft barrier>=150 px, min 60 px": dict(min_px=60, barrier=class_barrier(150, 0.0), **SMOOTH),
    "B-coarse: smooth + soft barrier>=150 px, min 120 px": dict(min_px=120, barrier=class_barrier(150, 0.0), **SMOOTH),
    "B-coarse+sub: as B-coarse + same-class sub-units dIC>=0.3": dict(
        min_px=120, barrier=class_barrier(150, 0.0), keep_distinct=dict(delta_min=0.3, d_min=1.0, min_sub_px=150),
        **SMOOTH),
}
SHORT = ["E", "E2", "B-medium", "B-coarse", "B-coarse+sub"]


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
            lab, mat = segment(ic, mask, **kw)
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
