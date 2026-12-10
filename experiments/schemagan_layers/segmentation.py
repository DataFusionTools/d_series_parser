"""Step 1 of the method: segmentation of a SchemaGAN IC matrix into soil layers.

The number of layers is not fixed; it follows from the data:
  a. smooth the IC slightly, mostly horizontally (only steers WHERE boundaries go)
  b. region merging: start from single pixels and repeatedly merge the two neighbouring regions with the
     most similar mean IC, as long as they differ by at most DIC
  c. soft class barrier: two regions that are both at least BARRIER_PX large and whose mean IC falls in
     different soil classes are never merged (keeps real lenses, lets small noise patches merge)
  d. clean-up: regions smaller than MIN_PX join their most similar neighbour, then neighbouring regions of
     the same soil class are dissolved into one layer
Soil classes and statistics always use the raw (unsmoothed) IC.
"""
import heapq

import numpy as np
from scipy import ndimage as ndi

# Lengkeek / Robertson soil behaviour classes as in the SchemaGAN class plot: (name, upper IC bound, colour)
CLASSES = [("6 sand", 2.05, "#f2d16b"), ("5 sand mix", 2.60, "#e8a65d"),
           ("4 silt mix", 2.95, "#9cc97a"), ("3a silty clay-clay", 3.30, "#5fa8d3"),
           ("3b organic clay", 3.60, "#3d5a99"), ("2 organic/peat", np.inf, "#5b3a29")]
BOUNDS = [c[1] for c in CLASSES[:-1]]
NAMES = [c[0] for c in CLASSES]
COLORS = [c[2] for c in CLASSES]

# chosen settings (pixels; 1 px is about 0.22-0.30 m wide and 0.38 m high in the current sections)
DIC = 0.3            # max mean-IC difference for two regions to merge
SIGMA_X = 3.0        # horizontal smoothing (px)
SIGMA_Z = 0.5        # vertical smoothing (px)
BARRIER_PX = 150     # regions at least this large keep their soil class (no merge across classes)
MIN_PX = 120         # smallest region that may remain a layer

CROSS = ndi.generate_binary_structure(2, 1)


def load(path):
    """SchemaGAN IC csv -> (ic, mask); mask is True for soil, False above the ground surface (NaN)."""
    a = np.genfromtxt(path, delimiter=",")
    return a, ~np.isnan(a)


def classify(v):
    """IC -> class index 1..6 into CLASSES (1 = sand, 6 = peat)."""
    return np.searchsorted(BOUNDS, v, side="right") + 1


def smooth_ic(ic, mask, sigma_x=SIGMA_X, sigma_z=SIGMA_Z):
    """Mask-aware anisotropic Gaussian (normalised convolution): air above the ground does not bleed in."""
    if sigma_x == 0 and sigma_z == 0:
        return ic
    num = ndi.gaussian_filter(np.where(mask, ic, 0.0), (sigma_z, sigma_x), mode="nearest")
    den = ndi.gaussian_filter(mask.astype(float), (sigma_z, sigma_x), mode="nearest")
    return np.where(mask, num / np.maximum(den, 1e-12), np.nan)


def split_components(labels, mask):
    """Give every connected part of a label its own label (4-connectivity)."""
    out = np.zeros(labels.shape, int)
    n = 0
    for lab in np.unique(labels[mask]):
        cc, k = ndi.label((labels == lab) & mask, structure=CROSS)
        out[cc > 0] = cc[cc > 0] + n
        n += k
    return out


def merge_small(labels, ic, min_px):
    """Repeatedly let the smallest region (< min_px) join the neighbour with the closest mean IC."""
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
        labels[reg] = nbrs[np.argmin([abs(ic[labels == n].mean() - m) for n in nbrs])]


def adjacency(lab):
    pairs = set()
    for a, b in ((lab[:, :-1], lab[:, 1:]), (lab[:-1, :], lab[1:, :])):
        ok = (a > 0) & (b > 0) & (a != b)
        pairs |= {(min(i, j), max(i, j)) for i, j in zip(a[ok], b[ok])}
    return pairs


def class_barrier(min_px=BARRIER_PX):
    """Merge rule: forbid merging two regions of at least min_px whose mean IC is in different classes."""
    def blocked(ni, mi, nj, mj, d):
        return min(ni, nj) >= min_px and classify(mi) != classify(mj)
    return blocked


def pixel_merge(ic, mask, dic=DIC, barrier=None):
    """Greedy region merging from single pixels, most similar pair (smallest |mean IC difference|) first.

    barrier(n_i, mean_i, n_j, mean_j, d) -> True forbids that merge."""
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
        a, b = idx[: h - dy, : w - dx], idx[dy:, dx:]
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
        if barrier is not None and barrier(count[i], total[i] / count[i], count[j], total[j] / count[j], d):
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


def dissolve(lab, ic, keep_apart=None):
    """Merge neighbouring regions whose mean IC is in the same soil class (most similar pair first).

    keep_apart(stats_a, stats_b) -> True keeps that pair separate (only used by history experiments)."""
    lab = split_components(lab, lab > 0)
    st = {}
    for i in np.unique(lab[lab > 0]):
        v = ic[lab == i]
        st[i] = dict(n=v.size, s=v.sum(), ss=(v ** 2).sum())

    def stat(i):
        m = st[i]["s"] / st[i]["n"]
        return dict(n=st[i]["n"], mean=m, var=max(st[i]["ss"] / st[i]["n"] - m ** 2, 0))

    parent = {i: i for i in st}

    def find(i):
        while parent[i] != i:
            i = parent[i]
        return i

    nb = {i: set() for i in st}
    for i, j in adjacency(lab):
        nb[i].add(j)
        nb[j].add(i)
    while True:
        best = None
        for i in st:
            if parent[i] != i:
                continue
            for j in nb[i]:
                if j <= i or parent[j] != j:
                    continue
                a, b = stat(i), stat(j)
                if classify(a["mean"]) != classify(b["mean"]):
                    continue
                if keep_apart is not None and keep_apart(a, b):
                    continue
                d = abs(a["mean"] - b["mean"])
                if best is None or d < best[0]:
                    best = (d, i, j)
        if best is None:
            break
        _, i, j = best
        parent[j] = i
        for k in ("n", "s", "ss"):
            st[i][k] += st[j][k]
        nb[i] = {find(n) for n in nb[i] | nb[j]} - {i}
        for n in nb[i]:
            nb[n] = {find(k) for k in nb[n]} - {n}
    out = np.zeros_like(lab)
    for i in st:
        out[lab == i] = find(i)
    return relabel(out)


def relabel(lab):
    out = np.zeros_like(lab)
    for k, i in enumerate(np.unique(lab[lab > 0]), 1):
        out[lab == i] = k
    return out


def layer_classes(lab, ic):
    """Soil class of every layer = class of its mean raw IC."""
    mat = np.zeros_like(lab)
    for i in np.unique(lab[lab > 0]):
        mat[lab == i] = classify(ic[lab == i].mean())
    return mat


def segment(ic, mask, dic=DIC, sigma_x=SIGMA_X, sigma_z=SIGMA_Z, barrier_px=BARRIER_PX, min_px=MIN_PX,
            stages=False):
    """IC matrix -> (layer labels 1..n, soil class per pixel). With stages=True also the intermediate rasters."""
    smooth = smooth_ic(ic, mask, sigma_x, sigma_z)
    merged = pixel_merge(smooth, mask, dic, class_barrier(barrier_px))
    lab = merge_small(split_components(merged, mask), ic, min_px)
    lab = dissolve(lab, ic)
    lab = merge_small(lab, ic, min_px)
    lab = dissolve(lab, ic)
    mat = layer_classes(lab, ic)
    if stages:
        return lab, mat, dict(smoothed=smooth, merged=split_components(merged, mask))
    return lab, mat


def layer_stats(lab, ic, dx=1.0, dz=1.0):
    """IC statistics per layer (input for assigning soil parameters later)."""
    rows = []
    for i in np.unique(lab[lab > 0]):
        m = lab == i
        v = ic[m]
        rr, cc = np.nonzero(m)
        ncols = len(np.unique(cc))
        rows.append(dict(layer=int(i), soil_class=NAMES[classify(v.mean()) - 1], n_px=int(v.size),
                         area_m2=round(v.size * dx * dz, 1), x_min=cc.min() * dx, x_max=(cc.max() + 1) * dx,
                         mean_thickness_m=round(v.size / ncols * dz, 2),
                         ic_mean=round(v.mean(), 3), ic_std=round(v.std(), 3),
                         ic_p10=round(np.percentile(v, 10), 3), ic_p50=round(np.median(v), 3),
                         ic_p90=round(np.percentile(v, 90), 3), ic_min=round(v.min(), 3), ic_max=round(v.max(), 3),
                         frac_px_in_layer_class=round(float(np.mean(classify(v) == classify(v.mean()))), 3)))
    return rows
