"""Compare segmentation methods (no fixed number of layers) on SchemaGAN IC grids.

STATUS: HISTORY (development only, not the current method), step 1 (segmentation). First comparison of segmentation options without a fixed number of
layers: pixel classes, classify-first, region merging (dIC 0.2 / 0.3), Ward, Felzenszwalb, Gaussian
mixture. Region merging was kept and became the core of the method (d_series_parser.schemagan_layers.segmentation).
Output: local_data/history/step1_segmentation_alternatives/segmentation_options/
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # method modules + config
import glob
import heapq
import os
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage as ndi
from skimage.segmentation import felzenszwalb, find_boundaries
from sklearn.cluster import AgglomerativeClustering
from sklearn.feature_extraction.image import grid_to_graph
from sklearn.mixture import GaussianMixture
from config import HISTORY, SCHEMAGAN

DATA = str(SCHEMAGAN)
OUT = str(HISTORY / "step1_segmentation_alternatives" / "segmentation_options")
os.makedirs(OUT, exist_ok=True)
ROBERTSON = [1.31, 2.05, 2.6, 2.95, 3.6]
DIC = 0.3        # IC contrast that separates two units
MIN_PX = 40      # minimum region size (pixels), all methods
CROSS = ndi.generate_binary_structure(2, 1)


def load(f):
    a = np.genfromtxt(f, delimiter=",")
    return a, ~np.isnan(a)


def split_components(labels, mask):
    out = np.zeros(labels.shape, int)
    n = 0
    for lab in np.unique(labels[mask]):
        cc, k = ndi.label((labels == lab) & mask, structure=CROSS)
        out[cc > 0] = cc[cc > 0] + n
        n += k
    return out


def merge_small(labels, ic, min_px):
    labels = labels.copy()
    while True:
        ids, counts = np.unique(labels[labels > 0], return_counts=True)
        if counts.min() >= min_px or len(ids) == 1:
            return labels
        s = ids[np.argmin(counts)]
        reg = labels == s
        ring = ndi.binary_dilation(reg, CROSS) & ~reg & (labels > 0)
        nbrs = np.unique(labels[ring])
        m = ic[reg].mean()
        best = nbrs[np.argmin([abs(ic[labels == n].mean() - m) for n in nbrs])]
        labels[reg] = best


def ward_threshold(ic, mask, thr):
    conn = grid_to_graph(*ic.shape, mask=mask)
    model = AgglomerativeClustering(n_clusters=None, distance_threshold=thr,
                                    linkage="ward", connectivity=conn)
    lab = np.zeros(ic.shape, int)
    lab[mask] = model.fit(ic[mask].reshape(-1, 1)).labels_ + 1
    return lab


def felz(ic, mask, scale):
    img = np.where(mask, ic, 0.0)
    lab = felzenszwalb(img, scale=scale, sigma=0.5, min_size=10) + 1
    lab[~mask] = 0
    return lab


def sbt_classes(ic, mask):
    cls = np.digitize(ic, ROBERTSON) + 1
    cls[~mask] = 0

    def mode(v):
        v = v[v > 0].astype(int)
        return np.bincount(v).argmax() if len(v) else 0

    # 3x3 majority filter inside the mask to suppress speckle at class edges
    sm = ndi.generic_filter(cls, mode, size=3, mode="constant", cval=0)
    sm[~mask] = 0
    return sm


def region_merge(ic, mask, dic):
    """Merge adjacent regions (from pixels) in order of smallest mean-IC difference until > dic."""
    h, w = ic.shape
    idx = -np.ones(ic.shape, int)
    idx[mask] = np.arange(mask.sum())
    n_px = int(mask.sum())
    parent = np.arange(n_px)
    total = ic[mask].astype(float).copy()
    count = np.ones(n_px)
    version = np.zeros(n_px, int)
    nbrs = [set() for _ in range(n_px)]
    for dy, dx in ((0, 1), (1, 0)):
        a = idx[: h - dy, : w - dx]
        b = idx[dy:, dx:]
        ok = (a >= 0) & (b >= 0)
        for i, j in zip(a[ok], b[ok]):
            nbrs[i].add(j)
            nbrs[j].add(i)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    heap = [(abs(total[i] - total[j]), i, j, 0, 0) for i in range(n_px) for j in nbrs[i] if i < j]
    heapq.heapify(heap)
    while heap:
        d, i, j, vi, vj = heapq.heappop(heap)
        if d > dic:
            break
        if parent[i] != i or parent[j] != j or version[i] != vi or version[j] != vj:
            continue
        parent[j] = i
        total[i] += total[j]
        count[i] += count[j]
        version[i] += 1
        nbrs[i] = {find(n) for n in nbrs[i] | nbrs[j]} - {i}
        mi = total[i] / count[i]
        for n in nbrs[i]:
            nbrs[n] = {find(k) for k in nbrs[n]} - {n}
            a, b = min(i, n), max(i, n)
            heapq.heappush(heap, (abs(mi - total[n] / count[n]), a, b, version[a], version[b]))
    lab = np.zeros(ic.shape, int)
    lab[mask] = np.array([find(i) for i in range(n_px)]) + 1
    return lab


def gmm_bic(ic, mask, kmax=8):
    x = ic[mask].reshape(-1, 1)
    fits = [GaussianMixture(k, random_state=0).fit(x) for k in range(1, kmax + 1)]
    best = fits[int(np.argmin([g.bic(x) for g in fits]))]
    lab = np.zeros(ic.shape, int)
    lab[mask] = best.predict(x) + 1
    return lab, best.n_components


def metrics(lab, ic, mask):
    ids, counts = np.unique(lab[mask], return_counts=True)
    wstd = sum(ic[lab == i].std() * c for i, c in zip(ids, counts)) / counts.sum()
    edges = ((lab[:, 1:] != lab[:, :-1]) & mask[:, 1:] & mask[:, :-1]).sum() + \
            ((lab[1:] != lab[:-1]) & mask[1:] & mask[:-1]).sum()
    return dict(n=len(ids), min_px=int(counts.min()), w_std=round(float(wstd), 3), edges=int(edges))


def mean_image(lab, ic, mask):
    out = np.full(ic.shape, np.nan)
    for i in np.unique(lab[mask]):
        out[lab == i] = ic[lab == i].mean()
    return out


def main():
    files = sorted(glob.glob(os.path.join(DATA, "*.csv")))
    print("Ward distance_threshold sweep (#regions before small-merge):")
    for f in files:
        ic, mask = load(f)
        row = [len(np.unique(ward_threshold(ic, mask, t)[mask])) for t in (2, 5, 10, 20, 40)]
        print(f"  {os.path.basename(f)[:9]}  T=2,5,10,20,40 ->", row)

    print("\nFelzenszwalb scale sweep (#regions before small-merge):")
    for f in files:
        ic, mask = load(f)
        print(f"  {os.path.basename(f)[:9]}  scale=1,5,20,50 ->",
              [len(np.unique(felz(ic, mask, s)[mask])) for s in (1, 5, 20, 50)])

    print(f"\nRegion-merge dIC sweep (#regions after small-merge, MIN_PX={MIN_PX}):")
    for f in files:
        ic, mask = load(f)
        print(f"  {os.path.basename(f)[:9]}  dIC=0.2,0.3,0.4,0.5 ->",
              [len(np.unique(merge_small(split_components(region_merge(ic, mask, d), mask), ic, MIN_PX)[mask]))
               for d in (0.2, 0.3, 0.4, 0.5)])

    print(f"\nFinal comparison (dIC={DIC}, MIN_PX={MIN_PX}, ward T=10, felz scale=20):")
    for f in files:
        ic, mask = load(f)
        name = os.path.basename(f)[:9]
        methods = {}
        t = time.time(); methods["ward T=10"] = ward_threshold(ic, mask, 10); tw = time.time() - t
        methods["felzenszwalb s=20"] = felz(ic, mask, 20)
        methods["Robertson SBT + majority"] = sbt_classes(ic, mask)
        t = time.time(); methods[f"region merge dIC={DIC}"] = region_merge(ic, mask, DIC); tr = time.time() - t
        g, k = gmm_bic(ic, mask)
        methods[f"GMM-BIC (k={k})"] = g

        fig, axs = plt.subplots(len(methods) + 1, 1, figsize=(13, 2.0 * (len(methods) + 1)))
        axs[0].imshow(ic, cmap="viridis_r", vmin=1, vmax=4.2, aspect="auto")
        axs[0].set_title(f"{name}: SchemaGAN IC input", fontsize=9)
        for ax, (mname, lab) in zip(axs[1:], methods.items()):
            lab = merge_small(split_components(lab, mask), ic, MIN_PX)
            m = metrics(lab, ic, mask)
            print(f"  {name}  {mname:28s} {m}")
            ax.imshow(mean_image(lab, ic, mask), cmap="viridis_r", vmin=1, vmax=4.2, aspect="auto")
            b = np.ma.masked_where(~find_boundaries(lab, mode="inner") | ~mask, np.ones(ic.shape))
            ax.imshow(b, cmap="gray_r", vmin=0, vmax=1, aspect="auto", interpolation="nearest")
            ax.set_title(f"{mname}: {m['n']} regions, area-weighted IC std {m['w_std']}", fontsize=9)
        for ax in axs:
            ax.set_xticks([]); ax.set_yticks([])
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, f"compare_{name}.png"), dpi=80)
        plt.close(fig)
        print(f"  ({name}: ward {tw:.1f}s, region merge {tr:.1f}s)")


if __name__ == "__main__":
    main()
