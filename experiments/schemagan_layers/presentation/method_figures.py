"""Figures that explain the method step by step (for the presentation).

STATUS: METHOD (presentation). Uses segmentation.segment(stages=True) on one section, in real coordinates.
Output: local_data/presentation/figures/
  segmentation_steps_<section>.png   IC -> pixel classes -> smoothed IC -> region merging -> final layers
  soft_barrier_lens_<section>.png    zoom on the 3a lens: pixel classes / merging without barrier / with soft barrier
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # method modules + config

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

import segmentation as seg
from config import PRESENTATION, SCHEMAGAN
from ground_surface import load_frame

SECTION = "cs_O62,7"
LENS_BOX = (5, 45, 1.0, 7.3)          # x0, x1 (m), z0, z1 (m NAP) of the lens zoom on O62,7
OUT = PRESENTATION / "figures"
CMAP = ListedColormap(seg.COLORS)


def show_classes(ax, mat, mask, ext):
    ax.imshow(np.ma.masked_where(~mask, mat - 1), cmap=CMAP, vmin=-0.5, vmax=len(seg.COLORS) - 0.5,
              aspect="auto", interpolation="nearest", extent=ext)


def show_bounds(ax, lab, ext, lw=0.7):
    """Thin black lines on the pixel edges between two different regions (soil only)."""
    x0, x1, z0, z1 = ext
    dx, dz = (x1 - x0) / lab.shape[1], (z1 - z0) / lab.shape[0]
    segs = []
    rr, cc = np.nonzero((lab[:, :-1] != lab[:, 1:]) & (lab[:, :-1] > 0) & (lab[:, 1:] > 0))
    segs += [[(x0 + (c + 1) * dx, z1 - r * dz), (x0 + (c + 1) * dx, z1 - (r + 1) * dz)] for r, c in zip(rr, cc)]
    rr, cc = np.nonzero((lab[:-1] != lab[1:]) & (lab[:-1] > 0) & (lab[1:] > 0))
    segs += [[(x0 + c * dx, z1 - (r + 1) * dz), (x0 + (c + 1) * dx, z1 - (r + 1) * dz)] for r, c in zip(rr, cc)]
    ax.add_collection(LineCollection(segs, colors="k", linewidths=lw))


def region_classes(lab, ic):
    """Class of the mean raw IC of every region (for colouring intermediate regions)."""
    return seg.layer_classes(lab, ic)


def style(ax, title):
    ax.set_title(title, fontsize=10, loc="left")
    ax.set_ylabel("m NAP", fontsize=8)
    ax.tick_params(labelsize=7)


def legend(fig, y=0.0):
    fig.legend(handles=[Patch(color=c, label=n) for c, n in zip(seg.COLORS, seg.NAMES)], loc="lower center",
               ncol=len(seg.NAMES), fontsize=9, frameon=False, bbox_to_anchor=(0.5, y))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ic, mask = seg.load(SCHEMAGAN / f"{SECTION}_schemagan_output_masked.csv")
    fr, _, _ = load_frame(SECTION)
    h, w = ic.shape
    dx, dz, top = fr["col_width_m"], fr["row_height_m"], fr["top_m_nap"]
    ext = (0, w * dx, top - h * dz, top)
    lab, mat, st = seg.segment(ic, mask, stages=True)
    merged = st["merged"]
    n_merged, n_final = len(np.unique(merged[mask])), len(np.unique(lab[mask]))

    # ---- figure 1: the five stages of step 1
    fig, axs = plt.subplots(5, 1, figsize=(15, 14), sharex=True)
    im = axs[0].imshow(ic, cmap="viridis_r", vmin=1, vmax=4.2, aspect="auto", extent=ext)
    style(axs[0], "a) SchemaGAN input: IC per pixel (32 x 512 pixels)")
    fig.colorbar(im, ax=axs[0], pad=0.01, fraction=0.02).set_label("IC", fontsize=8)
    show_classes(axs[1], seg.classify(ic), mask, ext)
    style(axs[1], "b) Every pixel classified on its own: noisy where IC is close to a class limit -> NOT used as "
                  "geometry, only to define the classes")
    im = axs[2].imshow(st["smoothed"], cmap="viridis_r", vmin=1, vmax=4.2, aspect="auto", extent=ext)
    style(axs[2], f"c) IC smoothed along the layers ({seg.SIGMA_X:g} px horizontal x {seg.SIGMA_Z:g} px vertical "
                  f"= {seg.SIGMA_X * dx:.1f} x {seg.SIGMA_Z * dz:.2f} m): only steers where boundaries go")
    fig.colorbar(im, ax=axs[2], pad=0.01, fraction=0.02).set_label("IC", fontsize=8)
    show_classes(axs[3], region_classes(merged, ic), mask, ext)
    show_bounds(axs[3], merged, ext)
    style(axs[3], f"d) Region merging (stop at {seg.DIC} IC difference, soft class barrier from {seg.BARRIER_PX} px): "
                  f"{n_merged} regions, many of them tiny")
    show_classes(axs[4], mat, mask, ext)
    show_bounds(axs[4], lab, ext)
    for i in np.unique(lab[mask]):
        rr, cc = np.nonzero(lab == i)
        k = np.argmin((rr - rr.mean()) ** 2 + ((cc - cc.mean()) / 8) ** 2)
        axs[4].text((cc[k] + .5) * dx, top - (rr[k] + .5) * dz, str(i), fontsize=8, ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.7))
    style(axs[4], f"e) Clean-up: regions < {seg.MIN_PX} px join the most similar neighbour, neighbours of the same "
                  f"class are joined -> {n_final} layers")
    axs[4].set_xlabel("distance along the section (m)", fontsize=9)
    for ax in axs[1:]:
        if ax is not axs[2]:
            fig.colorbar(im, ax=ax, pad=0.01, fraction=0.02).ax.set_visible(False)   # keep all panels the same width
    fig.suptitle(f"{SECTION}: step 1, segmentation", x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    legend(fig)
    fig.savefig(OUT / f"segmentation_steps_{SECTION}.png", dpi=110)
    plt.close(fig)

    # ---- figure 2: why the soft class barrier (lens zoom)
    lab_nb, mat_nb = seg.segment(ic, mask, barrier_px=10 ** 9)
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
    panels = ((seg.classify(ic), None, "pixel classes: a 3a lens (light blue) inside 3b clay (dark blue)"),
              (mat_nb, lab_nb, f"merging WITHOUT barrier: {len(np.unique(lab_nb[mask]))} layers, lens lost"),
              (mat, lab, f"merging WITH soft barrier (method): {n_final} layers, lens kept"))
    for ax, (m, l, ttl) in zip(axs, panels):
        show_classes(ax, m, mask, ext)
        if l is not None:
            show_bounds(ax, l, ext)
        ax.set_xlim(*LENS_BOX[:2]); ax.set_ylim(*LENS_BOX[2:])
        ax.set_title(ttl, fontsize=10, loc="left"); ax.tick_params(labelsize=7)
        ax.set_xlabel("distance along the section (m)", fontsize=8)
    axs[0].set_ylabel("m NAP", fontsize=8)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    legend(fig)
    fig.savefig(OUT / f"soft_barrier_lens_{SECTION}.png", dpi=110)
    plt.close(fig)
    print("figures in", OUT)


if __name__ == "__main__":
    main()
