"""AHN surface vs the SchemaGAN mask and the current pipeline surface, in REAL coordinates (dist m, m NAP).

STATUS: HISTORY (development only, not the current method), step 2 (ground surface). AHN profile vs the SchemaGAN mask staircase vs the method v2 surface,
in real coordinates. Showed the real pixel size and led to the AHN surface of the method.
Output: local_data/history/step2_ground_surface_alternatives/ahn_vs_mask/
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # method modules + config
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from step2_stair_step_diagnosis import PIPE, read, top_line
from config import AHN, HISTORY, SCHEMAGAN

OUT = HISTORY / "step2_ground_surface_alternatives" / "ahn_vs_mask"
OUT.mkdir(parents=True, exist_ok=True)


def frame_and_ground(sec):
    fr = json.loads((AHN / f"{sec}_schemagan_frame.json").read_text())
    p = pd.read_csv(AHN / fr["profile_csv"])
    p.columns = [c.lower() for c in p.columns]
    return fr, p.dropna(subset=["dist", "elev_nap"])


for sec in ("cs_O62,7", "cs_O63,5", "cs_O65,7"):
    fr, p = frame_and_ground(sec)
    cw, rh, top = fr["col_width_m"], fr["row_height_m"], fr["top_m_nap"]
    mask = ~np.isnan(np.genfromtxt(SCHEMAGAN / f"{sec}_schemagan_output_masked.csv", delimiter=","))
    edge = top - np.argmax(mask, axis=0) * rh                                  # top edge of the soil pixels
    xe = np.arange(513) * cw
    cur = top_line(read(PIPE / sec / "step4_dstability_layers.geojson"))       # pipeline units: 1 px = "1 m"
    cur_real = np.c_[cur[:, 0] * cw, top + cur[:, 1] * rh]
    crest = p["dist"][p["elev_nap"].idxmax()]

    fig, axs = plt.subplots(2, 1, figsize=(16, 9), gridspec_kw=dict(height_ratios=[1, 1.4]))
    for ax, (x0, x1) in zip(axs, [(0, fr["right_m"]), (crest - 22, crest + 22)]):
        ax.stairs(edge, xe, baseline=fr["bottom_m_nap"], fill=True, color="0.88", label="SchemaGAN soil pixels (mask)")
        ax.stairs(edge, xe, color="tab:blue", lw=0.8)
        ax.plot(cur_real[:, 0], cur_real[:, 1], "k-o", ms=2.5, lw=1.2, label="old pipeline surface (2 px simplify, 1 px = 1 m), rescaled")
        ax.plot(p["dist"], p["elev_nap"], color="tab:red", lw=1.4, label="AHN profile (true surface)")
        sel = (p["dist"] >= x0) & (p["dist"] <= x1)
        ax.set_xlim(x0, x1); ax.set_ylim(p["elev_nap"][sel].min() - 1.2, p["elev_nap"][sel].max() + 0.6)
        ax.set_xlabel("distance along section (m)"); ax.set_ylabel("m NAP"); ax.grid(lw=0.3)
    axs[1].set_aspect("equal")
    axs[0].set_title(f"{sec}: pixel {cw:.3f} m wide x {rh:.3f} m high, frame 0-{fr['right_m']:.1f} m x "
                     f"{fr['bottom_m_nap']:.0f}..{top:.2f} m NAP (vertical scale exaggerated)", fontsize=11)
    axs[1].set_title("zoom on the crest, equal scale", fontsize=10)
    axs[0].legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT / f"{sec}_AHN_vs_mask.png", dpi=110)
    plt.close(fig)
    print(sec, "saved")
