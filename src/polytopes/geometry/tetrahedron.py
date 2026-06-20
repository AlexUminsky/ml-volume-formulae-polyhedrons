from __future__ import annotations

import itertools

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
EDGE_PAIRS: tuple[tuple[int, int], ...] = tuple(itertools.combinations(range(4), 2))
N_EDGES: int = len(EDGE_PAIRS)
assert N_EDGES == 6


def sample_tetrahedra(
    n: int,
    rng: np.random.Generator,
    *,
    scale_range: tuple[float, float] = (0.5, 3.0),
    min_volume: float = 1e-06,
) -> tuple[FloatArray, FloatArray]:
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    edge_i = np.array([i for i, _ in EDGE_PAIRS], dtype=np.int64)
    edge_j = np.array([j for _, j in EDGE_PAIRS], dtype=np.int64)
    collected_edges: list[FloatArray] = []
    collected_vols: list[FloatArray] = []
    filled = 0
    while filled < n:
        batch = max(8, int((n - filled) * 1.5))
        verts = rng.standard_normal((batch, 4, 3))
        scales = rng.uniform(scale_range[0], scale_range[1], size=(batch, 1, 1))
        verts = verts * scales
        e1 = verts[:, 1] - verts[:, 0]
        e2 = verts[:, 2] - verts[:, 0]
        e3 = verts[:, 3] - verts[:, 0]
        vols = np.abs(np.einsum("bi,bi->b", np.cross(e1, e2), e3)) / 6.0
        valid = vols >= min_volume
        if not np.any(valid):
            continue
        good_verts = verts[valid]
        good_vols = vols[valid]
        diffs = good_verts[:, edge_i] - good_verts[:, edge_j]
        edges_sq = np.sum(diffs * diffs, axis=2)
        collected_edges.append(edges_sq.astype(np.float64, copy=False))
        collected_vols.append((good_vols**2).astype(np.float64, copy=False))
        filled += int(valid.sum())
    edges_out = np.concatenate(collected_edges, axis=0)[:n]
    vols_out = np.concatenate(collected_vols, axis=0)[:n]
    return (edges_out, vols_out)


__all__ = ["EDGE_PAIRS", "N_EDGES", "sample_tetrahedra"]
