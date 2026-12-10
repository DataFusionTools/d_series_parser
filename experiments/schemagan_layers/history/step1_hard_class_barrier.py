"""Hard class barrier: region merging, but never across a class boundary unless |dIC| < cross_dic.

STATUS: HISTORY (development only, not the current method), step 1 (segmentation). Region merging with a HARD class barrier (was 'E2'): regions >= 40 px
in different classes never merge. Rejected: keeps lenses but splits the section into 15-27 blocky
layers. Replaced by the SOFT barrier of the method (segmentation.class_barrier, from 150 px).
Output: local_data/history/step1_segmentation_alternatives/hard_class_barrier/ (full pipeline at pixel scale)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # method modules + config
import heapq

import numpy as np

from segmentation import BOUNDS


def region_merge_e2(ic, mask, dic=0.3, cross_dic=0.1, min_px=0):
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

    def cls(i):
        return np.searchsorted(BOUNDS, total[i] / count[i], side="right")

    heap = [(abs(total[i] - total[j]), i, j, 0, 0) for i in range(n_px) for j in nbrs[i] if i < j]
    heapq.heapify(heap)
    while heap:
        d, i, j, vi, vj = heapq.heappop(heap)
        if d > dic:
            break
        if parent[i] != i or parent[j] != j or version[i] != vi or version[j] != vj:
            continue
        if min(count[i], count[j]) >= min_px and cls(i) != cls(j) and d >= cross_dic:
            continue          # re-pushed automatically if either side changes later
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
