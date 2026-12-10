"""A: statistics per layer + are there meaningful same-class sub-units hidden inside the E layers?

STATUS: HISTORY (development only, not the current method), step 1 (segmentation). Do layers hide statistically different same-class sub-units?
Conclusion: very few, and Cohen's d is not useful on smooth SchemaGAN fields -> no statistical
splitting. Only the per-layer statistics were kept (layer_statistics.csv of the method).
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
from matplotlib.patches import Patch

from segmentation import BOUNDS, CLASSES, NAMES, adjacency, classify, layer_stats, load, smooth_ic
from step1_soft_barrier_variants import segment_variant as segment
from config import HISTORY, SCHEMAGAN

OUT = HISTORY / "step1_segmentation_alternatives" / "sublayer_statistics"
OUT.mkdir(parents=True, exist_ok=True)
COLORS = [c[2] for c in CLASSES]
NO_DISSOLVE = dict(delta_min=0.0, d_min=0.0, min_sub_px=0)


def write_csv(rows, path):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def class_bands(ax, horizontal=True):
    lims = [1.0] + BOUNDS + [4.4]
    for k in range(len(CLASSES)):
        (ax.axhspan if horizontal else ax.axvspan)(lims[k], lims[k + 1], color=COLORS[k], alpha=0.25, lw=0)


pairs_all, summary = [], []
for f in sorted(glob.glob(str(SCHEMAGAN / "*.csv"))):
    name = os.path.basename(f).split("_schemagan")[0]
    ic, mask = load(f)
    h, w = ic.shape
    lab, mat = segment(ic, mask)
    stats = layer_stats(lab, ic)
    write_csv(stats, OUT / f"{name}_E_layer_stats.csv")

    # sub-units: same pipeline but same-class neighbours are NOT dissolved
    sub, _ = segment(ic, mask, keep_distinct=NO_DISSOLVE)
    sst = {int(i): ic[sub == i] for i in np.unique(sub[mask])}
    host = {i: int(np.bincount(lab[sub == i]).argmax()) for i in sst}
    for i, j in sorted(adjacency(sub)):
        a, b = sst[i], sst[j]
        if classify(a.mean()) != classify(b.mean()):
            continue
        dm = abs(a.mean() - b.mean())
        sd = np.sqrt((a.var() * a.size + b.var() * b.size) / (a.size + b.size))
        pairs_all.append(dict(section=name, E_layer=host[i], soil_class=NAMES[classify(a.mean()) - 1],
                              n_a=a.size, n_b=b.size, mean_a=round(a.mean(), 3), mean_b=round(b.mean(), 3),
                              delta_mean=round(dm, 3), pooled_sd=round(sd, 3), cohens_d=round(dm / sd, 2)))

    # short-scale noise of the SchemaGAN field (what is NOT layering): residual after light smoothing
    resid = (ic - smooth_ic(ic, mask, 3, 0.5))[mask]
    summary.append(f"{name}: {len(stats)} E layers, {len(sst)} sub-units before same-class dissolve; "
                   f"short-scale IC noise sd = {resid.std():.3f}; within-layer sd range "
                   f"{min(s['ic_std'] for s in stats):.2f}-{max(s['ic_std'] for s in stats):.2f}")

    # figure: layer map + box plot per layer
    fig, axs = plt.subplots(2, 1, figsize=(16, 7.5), gridspec_kw=dict(height_ratios=[1, 1.4]))
    axs[0].imshow(np.ma.masked_where(~mask, mat - 1), cmap=ListedColormap(COLORS), vmin=-0.5,
                  vmax=len(COLORS) - 0.5, aspect="auto", interpolation="nearest")
    for s in stats:
        rr, cc = np.nonzero(lab == s["layer"])
        k = np.argmin((rr - rr.mean()) ** 2 + ((cc - cc.mean()) / 8) ** 2)
        axs[0].text(cc[k], rr[k], str(s["layer"]), fontsize=7, ha="center", va="center", weight="bold")
    axs[0].set_title(f"{name}: option E layers (numbers = layer id)", fontsize=9, loc="left")
    axs[0].set_xticks([]); axs[0].set_yticks([])
    order = sorted(stats, key=lambda s: s["ic_mean"])
    class_bands(axs[1])
    bp = axs[1].boxplot([ic[lab == s["layer"]] for s in order], whis=(10, 90), showfliers=False,
                        patch_artist=True, widths=0.6)
    for patch, s in zip(bp["boxes"], order):
        patch.set_facecolor(COLORS[NAMES.index(s["soil_class"])])
    for x, s in enumerate(order, 1):
        means = [sst[i].mean() for i in sst if host[i] == s["layer"]]
        axs[1].plot([x + 0.38] * len(means), means, "k_", ms=10)
        axs[1].text(x, 1.05, f"{s['area_m2']:.0f} m²\nsd {s['ic_std']:.2f}", fontsize=6.5, ha="center")
    axs[1].set_xticklabels([f"layer {s['layer']}" for s in order], fontsize=8)
    axs[1].set_ylim(1.0, 4.4)
    axs[1].set_ylabel("IC", fontsize=8)
    axs[1].set_title("IC per layer: box = 25-75 %, whiskers = 10-90 %, line = median; black ticks right of each "
                     "box = mean IC of the sub-units that were dissolved into that layer; background = class bands",
                     fontsize=9, loc="left")
    fig.legend(handles=[Patch(color=c, label=n) for c, n in zip(COLORS, NAMES)], loc="lower center", ncol=6,
               fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT / f"{name}_E_layer_stats.png", dpi=100)
    plt.close(fig)

write_csv(pairs_all, OUT / "same_class_subunit_pairs.csv")

# figure: which same-class sub-unit pairs would be "statistically different"?
dm = np.array([p["delta_mean"] for p in pairs_all])
cd = np.array([p["cohens_d"] for p in pairs_all])
nmin = np.array([min(p["n_a"], p["n_b"]) for p in pairs_all])
fig, ax = plt.subplots(figsize=(8, 5.5))
for sec, mk in zip(sorted({p["section"] for p in pairs_all}), "osD"):
    sel = np.array([p["section"] == sec for p in pairs_all])
    ax.scatter(dm[sel], cd[sel], s=np.clip(nmin[sel] / 5, 8, 200), marker=mk, alpha=0.6, label=sec)
ax.axvline(0.2, color="k", ls="--", lw=0.8)
ax.axvline(0.3, color="k", ls=":", lw=0.8)
ax.axhline(1.0, color="r", ls="--", lw=0.8)
ax.set_xlabel("difference in mean IC between two touching same-class sub-units")
ax.set_ylabel("Cohen's d = difference / pooled within-sub-unit sd")
ax.set_title("Same-class sub-units dissolved by option E (marker size = smaller sub-unit area)\n"
             "upper-right of both dashed lines = candidates to keep as separate layers", fontsize=9)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "same_class_subunit_pairs.png", dpi=100)
plt.close(fig)

for crit in [(0.2, 1.0, 40), (0.25, 1.0, 100), (0.3, 1.5, 100)]:
    k = sum((dm >= crit[0]) & (cd >= crit[1]) & (nmin >= crit[2]))
    summary.append(f"pairs with delta >= {crit[0]}, d >= {crit[1]}, both >= {crit[2]} px: {k} of {len(pairs_all)}")
(OUT / "summary.txt").write_text("\n".join(summary) + "\n")
print("\n".join(summary))
