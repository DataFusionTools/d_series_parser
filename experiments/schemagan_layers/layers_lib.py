"""Shared building blocks for the A/B/C experiments (segmentation variants + layer statistics).

STATUS: ADOPTED.
segment() with the B-coarse settings is the segmentation used by the pipeline; layer_stats() writes layer_statistics.csv.
"""
import heapq

import numpy as np
from scipy import ndimage as ndi

from compare_segmentation import load, merge_small, split_components  # noqa: F401
from vote import BOUNDS, CLASSES

CROSS = ndi.generate_binary_structure(2, 1)
NAMES = [c[0] for c in CLASSES]


def classify(v):
    return np.searchsorted(BOUNDS, v, side="right") + 1


def smooth_ic(ic, mask, sigma_x=0.0, sigma_z=0.0):
    """Mask-aware anisotropic Gaussian (normalised convolution): no bleeding of NaN/air into the soil."""
    if sigma_x == 0 and sigma_z == 0:
        return ic
    num = ndi.gaussian_filter(np.where(mask, ic, 0.0), (sigma_z, sigma_x), mode="nearest")
    den = ndi.gaussian_filter(mask.astype(float), (sigma_z, sigma_x), mode="nearest")
    out = np.where(mask, num / np.maximum(den, 1e-12), np.nan)
    return out


def adjacency(lab):
    pairs = set()
    for a, b in ((lab[:, :-1], lab[:, 1:]), (lab[:-1, :], lab[1:, :])):
        ok = (a > 0) & (b > 0) & (a != b)
        pairs |= {(min(i, j), max(i, j)) for i, j in zip(a[ok], b[ok])}
    return pairs


def pixel_merge(ic, mask, dic=0.3, barrier=None):
    """Greedy region merging from pixels by smallest |mean IC difference| (option E).

    barrier(n_i, mean_i, n_j, mean_j, d) -> True forbids that merge (option E2/B1 variants)."""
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


def class_barrier(min_px=40, cross_dic=0.0):
    """Forbid merging two established regions (>= min_px) whose means fall in different classes."""
    def f(ni, mi, nj, mj, d):
        return min(ni, nj) >= min_px and classify(mi) != classify(mj) and d >= cross_dic
    return f


def distinct(a, b, delta_min, d_min, min_sub_px):
    """Are two same-class regions different enough to stay separate layers?

    All three conditions must hold: practically relevant IC difference (delta_min, above SchemaGAN noise),
    clear separation relative to the internal spread (Cohen's d >= d_min) and both large enough."""
    if min(a["n"], b["n"]) < min_sub_px:
        return False
    dm = abs(a["mean"] - b["mean"])
    sd = np.sqrt((a["var"] * a["n"] + b["var"] * b["n"]) / (a["n"] + b["n"]))
    return dm >= delta_min and dm / max(sd, 1e-9) >= d_min


def dissolve(lab, ic, keep_distinct=None):
    """Merge adjacent regions of the same class (smallest difference first).

    keep_distinct=None: dissolve all (= option E). Otherwise dict(delta_min, d_min, min_sub_px)."""
    lab = split_components(lab, lab > 0)
    st = {}
    for i in np.unique(lab[lab > 0]):
        v = ic[lab == i]
        st[i] = dict(n=v.size, s=v.sum(), ss=(v ** 2).sum())
    stat = lambda i: dict(n=st[i]["n"], mean=st[i]["s"] / st[i]["n"],
                          var=max(st[i]["ss"] / st[i]["n"] - (st[i]["s"] / st[i]["n"]) ** 2, 0))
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
                if keep_distinct and distinct(a, b, **keep_distinct):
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
    mat = np.zeros_like(lab)
    for i in np.unique(lab[lab > 0]):
        mat[lab == i] = classify(ic[lab == i].mean())
    return mat


def segment(ic, mask, dic=0.3, min_px=40, sigma_x=0.0, sigma_z=0.0, barrier=None, keep_distinct=None):
    """Full segmentation: (smooth) -> pixel merge -> small-region cleanup -> same-class dissolve.

    Smoothing only steers WHERE boundaries go; classes and statistics always use the raw IC."""
    seg = pixel_merge(smooth_ic(ic, mask, sigma_x, sigma_z), mask, dic, barrier)
    lab = merge_small(split_components(seg, mask), ic, min_px)
    lab = dissolve(lab, ic, keep_distinct)
    lab = merge_small(lab, ic, min_px)
    lab = dissolve(lab, ic, keep_distinct)
    return lab, layer_classes(lab, ic)


def layer_stats(lab, ic, dx=1.0, dz=1.0):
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
