from __future__ import annotations

import itertools
from typing import cast

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import ConvexHull, QhullError

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
BASE_OCTA: FloatArray = np.array(
    [
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
    ],
    dtype=np.float64,
)
DIAGONAL_PAIRS: tuple[tuple[int, int], ...] = ((0, 1), (2, 3), (4, 5))
_ANTIPODAL_PAIRS: frozenset[tuple[int, int]] = frozenset(DIAGONAL_PAIRS)
EDGE_PAIRS: tuple[tuple[int, int], ...] = tuple(
    ((i, j) for i, j in itertools.combinations(range(6), 2) if (i, j) not in _ANTIPODAL_PAIRS)
)
assert len(EDGE_PAIRS) == 12
_EDGE_SET: frozenset[tuple[int, int]] = frozenset(EDGE_PAIRS)


def _hull_edges(simplices: NDArray[np.int32]) -> frozenset[tuple[int, int]]:
    edges: set[tuple[int, int]] = set()
    for tri in simplices:
        a, b, c = (int(v) for v in tri)
        for u, v in ((a, b), (b, c), (c, a)):
            edges.add((u, v) if u < v else (v, u))
    return frozenset(edges)


def _identity_preserved(verts: FloatArray) -> NDArray[np.bool_]:
    projections = np.einsum("bij,ij->bi", verts, BASE_OCTA)
    abs_verts = np.abs(verts)
    axis_argmax = np.argmax(abs_verts, axis=2)
    expected_axis = np.argmax(np.abs(BASE_OCTA), axis=1)
    axis_ok = np.all(axis_argmax == expected_axis[None, :], axis=1)
    sign_ok = np.all(projections > 0.0, axis=1)
    return cast(NDArray[np.bool_], axis_ok & sign_ok)


def sample_octahedra(
    n: int,
    rng: np.random.Generator,
    *,
    sigma: float = 0.4,
    scale_range: tuple[float, float] = (1.0, 5.0),
    min_volume: float = 1e-06,
    max_batches: int = 1000,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    edge_i = np.array([i for i, _ in EDGE_PAIRS], dtype=np.int64)
    edge_j = np.array([j for _, j in EDGE_PAIRS], dtype=np.int64)
    diag_i = np.array([i for i, _ in DIAGONAL_PAIRS], dtype=np.int64)
    diag_j = np.array([j for _, j in DIAGONAL_PAIRS], dtype=np.int64)
    collected_edges: list[FloatArray] = []
    collected_diags: list[FloatArray] = []
    collected_vols: list[FloatArray] = []
    filled = 0
    batches_used = 0
    while filled < n:
        if batches_used >= max_batches:
            raise RuntimeError(
                f"sample_octahedra exhausted max_batches={max_batches} after collecting {filled}/{n} accepted samples at sigma={sigma}. Lower sigma or raise max_batches."
            )
        batches_used += 1
        batch = max(16, int((n - filled) * 2.0))
        perturb = rng.normal(0.0, sigma, size=(batch, 6, 3))
        base = BASE_OCTA[None, :, :] + perturb
        scales = rng.uniform(scale_range[0], scale_range[1], size=(batch, 1, 1))
        verts = base * scales
        identity_mask = _identity_preserved(base)
        if not np.any(identity_mask):
            continue
        candidates = verts[identity_mask]
        accepted_verts: list[FloatArray] = []
        accepted_vols: list[float] = []
        for sample in candidates:
            try:
                hull = ConvexHull(sample)
            except QhullError:
                continue
            if len(hull.vertices) != 6 or len(hull.simplices) != 8:
                continue
            if hull.volume < min_volume:
                continue
            if _hull_edges(hull.simplices) != _EDGE_SET:
                continue
            accepted_verts.append(sample)
            accepted_vols.append(float(hull.volume))
        if not accepted_verts:
            continue
        verts_arr = np.stack(accepted_verts, axis=0)
        vols_arr = np.asarray(accepted_vols, dtype=np.float64)
        edge_diffs = verts_arr[:, edge_i] - verts_arr[:, edge_j]
        edges_sq = np.sum(edge_diffs * edge_diffs, axis=2)
        diag_diffs = verts_arr[:, diag_i] - verts_arr[:, diag_j]
        diags_sq = np.sum(diag_diffs * diag_diffs, axis=2)
        collected_edges.append(edges_sq.astype(np.float64, copy=False))
        collected_diags.append(diags_sq.astype(np.float64, copy=False))
        collected_vols.append((vols_arr**2).astype(np.float64, copy=False))
        filled += verts_arr.shape[0]
    edges_out = np.concatenate(collected_edges, axis=0)[:n]
    diags_out = np.concatenate(collected_diags, axis=0)[:n]
    vols_out = np.concatenate(collected_vols, axis=0)[:n]
    return (edges_out, diags_out, vols_out)


__all__ = ["BASE_OCTA", "DIAGONAL_PAIRS", "EDGE_PAIRS", "sample_octahedra"]
