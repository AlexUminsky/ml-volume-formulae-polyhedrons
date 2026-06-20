from __future__ import annotations

import math
from typing import cast

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
_SQRT_166_HALF = math.sqrt(166.0) / 2.0
_THREE_SQRT_31_HALF = 3.0 * math.sqrt(31.0) / 2.0
STEFFEN_VERTICES: FloatArray = np.array(
    [
        [0.0, -17.0 / 2.0, _SQRT_166_HALF],
        [0.0, 17.0 / 2.0, _SQRT_166_HALF],
        [-11.0 / 2.0, 0.0, 0.0],
        [11.0 / 2.0, 0.0, 0.0],
        [-1.98248, 0.834943, 3.45397],
        [6.89559, -4.79631, 0.218428],
        [-6.89559, 4.79631, 0.218428],
        [1.98248, -0.834943, 3.45397],
        [0.0, 0.0, -_THREE_SQRT_31_HALF],
    ],
    dtype=np.float64,
)
assert STEFFEN_VERTICES.shape == (9, 3)
STEFFEN_EDGE_PAIRS: tuple[tuple[int, int], ...] = (
    (0, 1),
    (0, 2),
    (0, 3),
    (1, 2),
    (1, 3),
    (0, 4),
    (0, 5),
    (1, 6),
    (1, 7),
    (2, 4),
    (2, 6),
    (3, 5),
    (3, 7),
    (2, 8),
    (3, 8),
    (4, 5),
    (4, 8),
    (5, 8),
    (6, 7),
    (6, 8),
    (7, 8),
)
assert len(STEFFEN_EDGE_PAIRS) == 21
STEFFEN_FACES: tuple[tuple[int, int, int], ...] = (
    (0, 1, 2),
    (0, 3, 1),
    (0, 2, 4),
    (0, 5, 3),
    (0, 4, 5),
    (1, 6, 2),
    (1, 3, 7),
    (1, 7, 6),
    (2, 8, 4),
    (2, 6, 8),
    (3, 5, 8),
    (3, 8, 7),
    (4, 8, 5),
    (6, 7, 8),
)
assert len(STEFFEN_FACES) == 14


def _edge_index_arrays() -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    i = np.array([u for u, _ in STEFFEN_EDGE_PAIRS], dtype=np.int64)
    j = np.array([v for _, v in STEFFEN_EDGE_PAIRS], dtype=np.int64)
    return (i, j)


_EDGE_I, _EDGE_J = _edge_index_arrays()


def steffen_signed_volume(vertices: FloatArray) -> float:
    if vertices.shape != (9, 3):
        raise ValueError(f"expected (9, 3) vertex array, got shape {vertices.shape}")
    total = 0.0
    for a, b, c in STEFFEN_FACES:
        va = vertices[a]
        vb = vertices[b]
        vc = vertices[c]
        total += float(np.dot(va, np.cross(vb, vc)))
    return total / 6.0


def sample_steffen(
    n: int, rng: np.random.Generator, *, scale_range: tuple[float, float] = (0.5, 2.0)
) -> tuple[FloatArray, FloatArray]:
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    lo, hi = scale_range
    if not 0 < lo < hi:
        raise ValueError(f"scale_range must satisfy 0 < low < high, got {scale_range}")
    base_edges_sq = np.sum((STEFFEN_VERTICES[_EDGE_I] - STEFFEN_VERTICES[_EDGE_J]) ** 2, axis=1)
    base_volume = abs(steffen_signed_volume(STEFFEN_VERTICES))
    scales = rng.uniform(lo, hi, size=n)
    edges_sq = scales[:, None] ** 2 * base_edges_sq[None, :]
    vols = scales**3 * base_volume
    vols_sq = vols**2
    return (
        cast(FloatArray, edges_sq.astype(np.float64, copy=False)),
        cast(FloatArray, vols_sq.astype(np.float64, copy=False)),
    )


__all__ = [
    "STEFFEN_EDGE_PAIRS",
    "STEFFEN_FACES",
    "STEFFEN_VERTICES",
    "sample_steffen",
    "steffen_signed_volume",
]
